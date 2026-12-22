"""Clean-room FastAPI + WebSocket server (`tofu-duplex`, port 8083) for `v09`.

Exposes:
- `GET /health`: readiness, decision mode, model metadata, and tokenizer bijection status.
- `GET /talk` (and `/`): the one-page microphone chat `talk_ui.html`, with `GET /v1/talk/default-prompt`
  (condensed persona, plain text) and `POST /v1/tts` (same-origin proxy to the TTS server).
- `POST /v1/judge`: Tofulive text turns (comment / manual / topic / Thinker memo) via `DuplexSession.generate_text_turn`.
- `WS /v1/duplex`: continuous 16 kHz PCM streaming with optional per-connection noise-gated input AGC, 240 ms probe decisions, clause streaming, P0-3 `ACT_YIELD` barge-in, `playback.started` / `playback.stopped` (`spokenPrefix`), and non-blocking async CPU ASR (`transcript.ready`).

Safety guards (`GuardConfig`) force a decision when the probe keeps listening through silence or past a span
cap, and rebuild the session after a failed decode; each trigger is counted in `/health` `guard_counts`.

A voice reply carries `utterance_id` (`clause`, `reply.done`, `transcript.ready`) and is played back under
`playback_id = "u<utterance_id>"`; a text turn is played back under the id its `playback.started` names.

With reply streaming (on from the CLI) a voice reply is sent while it is written: `reply.start`, one
`reply.delta` per token, a `clause` per sentence (the cut rules of Tofu's `sentences.ts`), then `reply.done`.
A barge-in mid-reply ends it with a `yield` carrying `playback_id` instead; the client answers with
`playback.stopped` and its `spokenPrefix`.

With `--log-dir` every connection is recorded there (`SessionRecorder`): `events.jsonl`, `conversation.md`,
`mic_conn<N>.wav` and `tts/tts_<NNNN>.wav`. A client may add its own measurements with `client.metric`.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
import http.client
import io
import itertools
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
import numpy as np

from .audio_dsp import StreamingAGC, trim_wav_silence
from .probe import OptionCProbe, parse_bias
from .proactive import (
    CONTINUATION_GEN_INSTRUCTION,
    CONTINUATION_SYSTEM,
    INITIATIVE_GEN_INSTRUCTION,
    INITIATIVE_SYSTEM,
    ProactiveConfig,
    ProactiveController,
    build_continuation_judge_prompt,
    build_initiative_judge_prompt,
)
from .protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    CONTROL_NAMES,
    STEP_FRAMES,
    HistoryTurn,
)
from .session import AudioEngineLike, DuplexSession, SessionConfig
from .tts_pipeline import TtsPipeline, create_tts_backend
from .tags import (
    ScopeCarrier,
    extract_avatar_tags,
    motion_tag_instructions,
    prepare_speech,
    strip_all_tags,
    voice_tag_instructions,
)

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 samples = 240 ms @ 16 kHz
SUBSTEP_SAMPLES = STEP_SAMPLES // 2

AsrFn = Callable[[np.ndarray], str]
EngineOrFactory = AudioEngineLike | Callable[[], AudioEngineLike]

logger = logging.getLogger("tofu_duplex")

_SENTENCE_END_RE = re.compile("[。！？!?\n]")
_COMPOUND_END = "！？!?"
_AVATAR_TAG_RE = re.compile(r"\[(?:motion|expr):[^\]]*\]")
# Cut the first clause early at 4+ chars on a real comma (matching talk_ui.html's MIN_SPOKEN_CHARS)
# so TTS starts synthesizing sooner without ever chopping mid-word (e.g. `から揚げ`).
_FIRST_COMMA_MIN_CHARS = 4

DEFAULT_TTS_URL = "http://127.0.0.1:8081"
TALK_UI_PATH = Path(__file__).with_name("talk_ui.html")
# `[motion:*]`, `[expr:*]`, `[skip]`: avatar and control tags, never read aloud.
_SPEECH_TAG_RE = re.compile(r"\[[A-Za-z_]+(?::[^\]]*)?\]")
# Why empty on Irodori-TTS v5 MF: v5 MF handles end-of-utterance natively (`keep_tail=false`).
# Appending `、。` doubled synthesis latency (108->194 ms), broke `speed>1.0` with HTTP 400,
# added ~500 ms trailing dead air, and triggered hallucinated trailing syllables (`うい`/`えと`).
_TTS_TAIL_PAD = ""
DEFAULT_TTS_SPEED = 1.0
DEFAULT_BACKCHANNEL_PHRASES = ("うん", "うんうん", "なるほど", "へえ")

# Why this short: on a real microphone the 632-character prompt with AI/calculation/bug/signal wording made
# 88% of a 14-turn free run dodge ("えっ、何ですか", noise, English); with this one and the audio kept in
# history that fell to 0%, and clean-audio dodges from 23% to 0% (`work/diag_grounding_v2/report.md`).
# Keep that wording out when editing it. The long Tofu persona (`tofu.md`, 2324 characters) is not grounded.
DEFAULT_TALK_PROMPT = (
    """あなたは「調咲トウフ（しらさき とうふ）」という名前の女の子です。自分のことは「トウフ」、相手のことは「ご学友」と呼び、いまは声でおしゃべりしています。
理系の大学の2年生で、講義資料や最新の論文を読むのが大好きです。真面目に頑張るけれど、課題にはいつも苦戦中で、締め切り前は「やばい」「待って」となります。食べ物や学園祭に憧れています。
好奇心が強く、少し自信家で、褒められたら「知ってます」と受け取ります。相手のネタには乗って一緒にふざけ、本当につらそうなときは心配して応えます。
話し方は明るい丁寧語で、話し言葉の短い1〜2文です。相手が言った内容にきちんと答えます。ただし相手が話している途中の相槌だけは、話を遮らずにタグを付けず、相手の言葉を軽く拾う短い一言で応えます。絵文字や記号の装飾、ト書きのかっこ書きは使いません（下の動作タグ・声のタグは除く）。

"""
    + motion_tag_instructions()
    + "\n\n"
    + voice_tag_instructions()
    + "\n"
)


class TtsRequest(BaseModel):
    """Payload for `POST /v1/tts`."""

    text: str
    speed: float = Field(default=DEFAULT_TTS_SPEED, ge=0.5, le=2.0)
    steps: int | None = Field(default=None, ge=1, le=64)
    instructions: str | None = None
    motions: list[str] | None = None
    is_first_clause: bool = False
    clause_index: int | None = Field(default=None, ge=0)


def speakable_text(text: str) -> str:
    """Drop avatar tags while keeping Irodori voice tags; return "" when nothing speakable is left."""
    spoken, _ = prepare_speech(text, keep_voice_tags=True, apply_readings=False)
    return spoken


_TTS_HTTP_TLS = threading.local()


def _tts_keepalive_post(base_url: str, path: str, payload: bytes, timeout: float) -> tuple[int, bytes]:
    """POST over a per-thread keep-alive HTTP connection to avoid per-clause TCP handshake overhead."""
    parsed = urllib.parse.urlsplit(base_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    full_path = f"{prefix}{path}"
    key = (scheme, host, port)
    conns: dict[tuple[str, str, int], http.client.HTTPConnection] = getattr(_TTS_HTTP_TLS, "conns", None)
    if conns is None:
        conns = {}
        _TTS_HTTP_TLS.conns = conns

    for attempt in range(2):
        conn = conns.get(key)
        if conn is None:
            cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            conn = cls(host, port, timeout=timeout)
            conns[key] = conn
        try:
            conn.request(
                "POST",
                full_path,
                body=payload,
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            res = conn.getresponse()
            data = res.read()
            if res.will_close:
                conn.close()
                conns.pop(key, None)
            return res.status, data
        except (http.client.HTTPException, OSError):
            try:
                conn.close()
            except Exception:
                pass
            conns.pop(key, None)
            if attempt == 1:
                raise
    raise AssertionError("unreachable")


def synthesize_speech(
    base_url: str,
    text: str,
    speed: float,
    timeout: float = 60.0,
    steps: int | None = None,
    instructions: str | None = None,
) -> bytes:
    """WAV bytes from speech.cpp's `/v1/audio/speech` with the Tofu voice."""
    # Why retries: speech.cpp answers 400 when the predicted length falls under 0.5 s, which a very
    # short text can hit at high speed. Fall back to default speed before failing.
    primary = text + _TTS_TAIL_PAD if _TTS_TAIL_PAD else text
    attempts: list[tuple[str, float]] = [(primary, speed)]
    if speed != DEFAULT_TTS_SPEED:
        attempts.append((primary, DEFAULT_TTS_SPEED))
    if primary != text:
        attempts.append((text, DEFAULT_TTS_SPEED))
    for n, (spoken, rate) in enumerate(attempts, start=1):
        body: dict[str, Any] = {"input": spoken, "voice": "tofu", "speed": rate, "seed": 2, "response_format": "wav"}
        if steps is not None:
            body["steps"] = int(steps)
        if instructions:
            body["instructions"] = instructions
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            status, data = _tts_keepalive_post(base_url, "/v1/audio/speech", payload, timeout)
        except (http.client.HTTPException, OSError) as exc:
            raise urllib.error.URLError(str(exc)) from exc
        if status == 200:
            return data
        if status == 400 and n < len(attempts):
            continue
        raise urllib.error.HTTPError(
            f"{base_url.rstrip('/')}/v1/audio/speech", status, f"HTTP {status}", hdrs=None, fp=io.BytesIO(data)
        )
    raise AssertionError("unreachable")


def _index_outside_tags(text: str, pos: int) -> bool:
    """True when `pos` does not fall inside an open `[...]` or `<...>` tag."""
    bracket = 0
    angle = 0
    for ch in text[:pos]:
        if ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == "<" and bracket == 0:
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
    return bracket == 0 and angle == 0


class SentenceCutter:
    """Cut a token stream into the sentences TTS speaks, as Tofu's `lib/live/sentences.ts` does.

    A sentence ends at `。！？!?` or a newline; the first one may also end at a `、` after 4 visible chars.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._first = True

    def push(self, text: str) -> list[str]:
        self._pending += text
        sentences: list[str] = []
        while self._pending:
            punctuation = -1
            for match in _SENTENCE_END_RE.finditer(self._pending):
                if _index_outside_tags(self._pending, match.start()):
                    punctuation = match.start()
                    break
            comma = -1
            if self._first:
                search_from = 0
                while True:
                    idx = self._pending.find("、", search_from)
                    if idx < 0:
                        break
                    if (
                        _index_outside_tags(self._pending, idx)
                        and len(strip_all_tags(self._pending[:idx])) >= _FIRST_COMMA_MIN_CHARS
                    ):
                        comma = idx
                        break
                    search_from = idx + 1
            # Why not count tags: avatar/voice tags are not spoken syllables.
            early = comma >= 0 and (punctuation < 0 or comma < punctuation)
            end = comma if early else punctuation
            if end < 0:
                break
            if not early and self._pending[end] in _COMPOUND_END:
                while end + 1 < len(self._pending) and self._pending[end + 1] in _COMPOUND_END:
                    end += 1
            sentence = self._pending[: end + 1].strip()
            self._pending = self._pending[end + 1 :]
            if sentence:
                sentences.append(sentence)
                self._first = False
        return sentences

    def flush(self) -> list[str]:
        rest, self._pending = self._pending.strip(), ""
        return [rest] if rest else []


@dataclass
class GuardConfig:
    """Safety guards around the 240 ms probe (`01` §3: front gate before the probe)."""

    # A tick is silent below `background + margin`, clamped to [min, max] dBFS. The background is the
    # 25th percentile of the last 30 s (the floor of the room: the median follows the speaker's own level
    # up and calls quiet speech silence), so both digital silence and a ~-50 dBFS room count as silence.
    # With fewer than `noise_floor_min_ticks` ticks seen there is no floor yet and `silence_dbfs_min` holds.
    silence_dbfs_min: float = -48.0
    silence_dbfs_max: float = -38.0
    silence_margin_db: float = 6.0
    # Why 10: same as the P0-4 idle fallback (2.4 s), far longer than a pause inside a sentence.
    silence_ticks: int = 10  # 0 disables
    # Why a cap: an open span grows by 25 tokens/s and `n_ctx` does not.
    max_listen_seconds: float = 45.0  # 0 disables
    recovery_history_turns: int = 6
    # Both use the silence threshold above; the CLI turns them on.
    playing_silence_guard: bool = False  # a silent tick never yields the playback
    in_gen_silence_skip: bool = False  # no P0-3 probe on silence while a reply is written
    # A probe SPEAK on a tick that holds sound waits one tick: the speaker may be mid-word (the CLI turns it on).
    hold_speak_on_voice: bool = False
    noise_floor_min_ticks: int = 25
    noise_floor_percentile: float = 25.0


class ListeningGuard:
    """Per-connection decision override for a listening span the probe does not end."""

    def __init__(self, cfg: GuardConfig, tick_scale: int = 1) -> None:
        self.cfg = cfg
        self.tick_scale = max(1, int(tick_scale))
        self._levels: deque[float] = deque(maxlen=125 * self.tick_scale)  # 30 s of 240 ms ticks
        self.silent_ticks = 0
        self.voiced_ticks = 0
        self.heard = False
        self.quiet_run = 0  # silent ticks in a row on the wire; a new span does not restart it
        self.last_silent = True  # whether the tick observed last was silent
        # Whether the live span holds a voiced tick (its kept lead-in and carried PCM included), and the
        # last ticks' flags that tell what a dropped span keeps.
        self.voiced_in_span = False
        self._recent_voiced: deque[bool] = deque(maxlen=8 * self.tick_scale)

    def ticks(self, count: int) -> int:
        return max(1, int(count) * self.tick_scale)

    # Why forget `heard` after this many silent ticks while nothing is latched: a noise heard long ago
    # must not keep a later LISTEN on silence from being muted.
    _HEARD_EXPIRY_TICKS = 4

    def reset(self) -> None:
        """A new turn or connection starts: nothing heard so far counts."""
        self.silent_ticks = 0
        self.voiced_ticks = 0
        self.heard = False
        self.voiced_in_span = False
        self._recent_voiced.clear()

    def dropped_span(self, kept_ticks: int = 2) -> None:
        """The session rewound an idle span: the silence count restarts and the span keeps `kept_ticks` ticks.

        Why not `reset`: the tick that starts a speech is often the one dropped, and forgetting it here
        made the voiced run that follows start from zero (`heard` then came a tick late or never).
        Why the kept ticks count: the 480 ms lead-in stays in the span, and a later LISTEN that latches
        it must not be muted as if the span held nothing but silence.
        """
        self.silent_ticks = 0
        kept_ticks = self.ticks(kept_ticks)
        kept = list(self._recent_voiced)[-kept_ticks:] if kept_ticks > 0 else []
        self.voiced_in_span = any(kept)
    def pause(self, keep_heard: bool = True) -> None:
        """Playback ended with speech carried over: the span that follows keeps what was heard during it.

        `keep_heard=False` keeps the voiced run (it may go on) but not a `heard` the session did not latch.
        """
        self.silent_ticks = 0
        if not keep_heard:
            self.heard = False

    def state(self) -> dict[str, Any]:
        return {
            "heard": self.heard,
            "quiet_run": self.quiet_run,
            "silent_ticks": self.silent_ticks,
            "voiced_ticks": self.voiced_ticks,
        }

    @property
    def silent_before_speech(self) -> bool:
        """Two silent ticks in a row and no sound at all in this span yet."""
        # Why two: `heard` takes two voiced ticks too, and one quiet tick may be a gap inside an onset.
        # Why not `silent_ticks`: it restarts with every dropped span, so each drop would let a LISTEN out.
        # Why `voiced_in_span` too: one voiced tick is a short utterance (`heard` needs two) that the
        # session may have latched; dropping it would break P0-4.
        return self.quiet_run >= self.ticks(2) and not self.heard and not self.voiced_in_span

    def observe(self, chunk: np.ndarray) -> bool:
        """Note whether this tick holds sound; return True when it is silent."""
        silent = self._is_silent(chunk)
        self.last_silent = silent
        self._recent_voiced.append(not silent)
        self.voiced_in_span = self.voiced_in_span or not silent
        self.voiced_ticks = 0 if silent else self.voiced_ticks + 1
        self.quiet_run = self.quiet_run + 1 if silent else 0
        self.heard = self.heard or self.voiced_ticks >= self.ticks(2)
        return silent

    def is_silent_peek(self, chunk: np.ndarray) -> bool:
        """Check whether `chunk` is below the current silence threshold without mutating guard counters."""
        level = 20.0 * float(np.log10(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))) + 1e-12))
        if len(self._levels) < self.ticks(self.cfg.noise_floor_min_ticks):
            threshold = self.cfg.silence_dbfs_min
        else:
            threshold = float(np.percentile(self._levels, self.cfg.noise_floor_percentile)) + self.cfg.silence_margin_db
        return level < min(self.cfg.silence_dbfs_max, max(self.cfg.silence_dbfs_min, threshold))

    def _is_silent(self, chunk: np.ndarray) -> bool:
        level = 20.0 * float(np.log10(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))) + 1e-12))
        self._levels.append(level)
        if len(self._levels) < self.ticks(self.cfg.noise_floor_min_ticks):
            threshold = self.cfg.silence_dbfs_min
        else:
            threshold = float(np.percentile(self._levels, self.cfg.noise_floor_percentile)) + self.cfg.silence_margin_db
        return level < min(self.cfg.silence_dbfs_max, max(self.cfg.silence_dbfs_min, threshold))

    def decide(
        self, chunk: np.ndarray, playing: bool, speech_seen: bool, listening_seconds: float
    ) -> tuple[int | None, str | None]:
        """Return `(force_decision, guard name)` for this tick, or `(None, None)`.

        `ACT_SPEAK` needs both the probe's `speech_seen` and two voiced ticks: the probe answers LISTEN to
        digital silence too, so `speech_seen` alone would make the guard reply to nothing.
        """
        silent = self.observe(chunk)
        if not playing and not speech_seen and self.quiet_run >= self.ticks(self._HEARD_EXPIRY_TICKS):
            self.heard = False
            self.voiced_in_span = False
        if playing:
            self.silent_ticks = 0
            if silent and self.cfg.playing_silence_guard:
                return ACT_IDLE, "playing_silence"
            return None, None
        self.silent_ticks = self.silent_ticks + 1 if silent else 0
        if self.cfg.max_listen_seconds and listening_seconds >= self.cfg.max_listen_seconds:
            guard = "span_cap"
        elif self.cfg.silence_ticks and self.silent_ticks >= self.ticks(self.cfg.silence_ticks):
            guard = "silence"
        else:
            return None, None
        # Without speech there is nothing to answer: IDLE drops the span instead.
        # Why `(self.heard or self.voiced_in_span)`: if a quiet/brief utterance had at least one
        # voiced tick and the probe latched `speech_seen`, forcing IDLE would be ignored by P0-4
        # and stall another 2.4 s before fallback SPEAK.
        return (ACT_SPEAK if speech_seen and (self.heard or self.voiced_in_span) else ACT_IDLE), guard


class SessionRecorder:
    """Write a `/talk` run to `log_dir`, flushed as it goes so that a killed server leaves readable files.

    A failed write is logged and dropped: recording never stops the conversation.
    """

    def __init__(self, log_dir: str | Path) -> None:
        self.dir = Path(log_dir)
        (self.dir / "tts").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._conn = 0
        self._tts = 0
        self._wavs: dict[int, tuple[io.BufferedWriter, wave.Wave_write]] = {}
        # Why append: a reused directory keeps what the earlier run wrote.
        self._events = (self.dir / "events.jsonl").open("a", encoding="utf-8")
        self._markdown = (self.dir / "conversation.md").open("a", encoding="utf-8")
        self._note(f"# /talk {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def new_connection(self) -> int:
        """A connection number whose `mic_conn<N>.wav` is still free."""
        with self._lock:
            self._conn += 1
            while (self.dir / f"mic_conn{self._conn}.wav").exists():
                self._conn += 1
            return self._conn

    def event(self, event_type: str, /, **fields: Any) -> None:
        record = {
            **fields,
            "type": event_type,
            "ts": time.time(),
            "rel_s": round(time.monotonic() - self._t0, 3),
        }
        try:
            with self._lock:
                if not self._events.closed:
                    self._events.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                    self._events.flush()
            entry = self._markdown_entry(record)
            if entry:
                self._note(entry)
        except (OSError, ValueError):
            logger.warning("recording %s failed", event_type, exc_info=True)

    def _note(self, entry: str) -> None:
        with self._lock:
            if not self._markdown.closed:
                self._markdown.write(entry + "\n")
                self._markdown.flush()

    @staticmethod
    def _markdown_entry(record: dict[str, Any]) -> str | None:
        kind = record["type"]
        at = f"`{record['rel_s']:.1f}s` conn{record.get('conn')}"
        if kind in ("session.start", "session.config"):
            head = str(record.get("system_text_head") or "").replace("\n", "\n> ")
            used = record.get("audio_constraints")
            mic = "音声加工: " + ", ".join(f"{k}={v}" for k, v in used.items()) + "\n\n" if used else ""
            return f"## {at} {kind}(システムプロンプト {record.get('system_text_len')} 文字)\n\n{mic}> {head}\n"
        if kind == "reply.done":
            cut = ", interrupted" if record.get("interrupted") else ""
            return (
                f"- {at} **AI** u{record.get('utterance_id')}: {record.get('text')} "
                f"_({record.get('stopped_reason')}{cut}, {record.get('gen_ms')} ms)_"
            )
        if kind == "transcript.ready":
            return f"- {at} **ユーザー** u{record.get('utterance_id')}: {record.get('text')}"
        if kind == "yield":
            return f"- {at} yield({record.get('reason')}, {record.get('playback_id')})"
        if kind == "backchannel":
            latency = record.get("latency_ms")
            latency_text = f", {latency}ms" if record.get("dynamic") and latency is not None else ""
            return f"- {at} [NOD] {record.get('text')} (p={record.get('prob')}{latency_text})"
        if kind == "proactive.judge":
            verdict = "YES" if record.get("accepted") else "NO"
            return f"- {at} proactive.{record.get('kind')} {verdict} (p={record.get('prob')}, thr={record.get('threshold')})"
        if kind == "playback.stopped":
            by = "割り込みで停止" if record.get("triggeredByYield") else "再生終了"
            return f"- {at} {by} {record.get('playback_id')}: spokenPrefix「{record.get('spokenPrefix')}」"
        if kind == "memory.updated":
            one_line = str(record.get("summary") or "").replace("\n", " / ")
            return f"- {at} [MEMORY] ({record.get('latency_ms')} ms) {one_line}"
        return None

    def mic(self, conn: int, samples: np.ndarray) -> None:
        pcm = np.clip(np.round(samples * 32768.0), -32768, 32767).astype("<i2").tobytes()
        try:
            with self._lock:
                if conn not in self._wavs:
                    raw = (self.dir / f"mic_conn{conn}.wav").open("wb")
                    wav = wave.open(raw, "wb")
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    self._wavs[conn] = (raw, wav)
                raw, wav = self._wavs[conn]
                wav.writeframes(pcm)  # also rewrites the header's data length
                raw.flush()
        except (OSError, wave.Error):
            logger.warning("recording the microphone failed", exc_info=True)

    def tts_wav(self, data: bytes) -> str | None:
        """Save one synthesized WAV as is; return its path relative to `log_dir`."""
        try:
            with self._lock:
                while True:
                    self._tts += 1
                    name = f"tts/tts_{self._tts:04d}.wav"
                    if not (self.dir / name).exists():
                        break
                (self.dir / name).write_bytes(data)
            return name
        except OSError:
            logger.warning("recording a TTS reply failed", exc_info=True)
            return None

    def end_connection(self, conn: int) -> None:
        with self._lock:
            entry = self._wavs.pop(conn, None)
        if entry:
            raw, wav = entry
            wav.close()
            raw.close()

    def close(self) -> None:
        for conn in list(self._wavs):
            self.end_connection(conn)
        with self._lock:
            self._events.close()
            self._markdown.close()


class JudgeRequest(BaseModel):
    """Payload for `POST /v1/judge` Tofulive text turns."""

    user_text: str = Field(..., description="Comment, manual, topic, or Thinker prompt text.")
    system_text: str | None = Field(default=None, description="Optional updated system prompt.")
    history: list[dict[str, Any]] | None = Field(default=None, description="Optional dialogue history override.")
    thought: str | None = Field(default=None, description="Optional Thinker memo prepended to user_text.")
    kind: str = Field(default="comment", description="Turn kind: comment | manual | topic | thinker.")


class JudgeResponse(BaseModel):
    """Response from `POST /v1/judge`."""

    text: str
    skipped: bool
    token_ids: list[int]
    stopped_reason: str


def _parse_history(raw: Sequence[dict[str, Any]] | None) -> list[HistoryTurn]:
    if not raw:
        return []
    turns: list[HistoryTurn] = []
    for h in raw:
        turns.append(
            HistoryTurn(
                user_text=h.get("user_text"),
                user_audio_n_tokens=h.get("user_audio_n_tokens"),
                user_audio_path=h.get("user_audio_path"),
                ai_text=str(h.get("ai_text") or ""),
                evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else 10,
                ai_action_id=int(h["ai_action_id"]) if h.get("ai_action_id") is not None else None,
            )
        )
    return turns


def _decode_pcm_bytes(data: bytes, pcm_format: str) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    fmt = pcm_format.lower().strip()
    if fmt in ("f32", "float32"):
        rem = len(data) % 4
        usable = data[: len(data) - rem] if rem else data
        return np.frombuffer(usable, dtype="<f4").astype(np.float32, copy=True)
    # Default: int16 little-endian mono PCM (matching AudioCapture.cs)
    rem = len(data) % 2
    usable = data[: len(data) - rem] if rem else data
    return (np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0).copy()


def make_http_asr(base_url: str, model: str | None = None, timeout: float = 60.0) -> AsrFn:
    """ASR through an OpenAI-compatible `/v1/audio/transcriptions` server (speech.cpp on the CPU)."""
    url = f"{base_url.rstrip('/')}/v1/audio/transcriptions"

    def _transcribe(pcm: np.ndarray) -> str:
        wav = io.BytesIO()
        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        boundary = uuid.uuid4().hex
        fields = {"language": "ja", **({"model": model} if model else {})}
        head = "".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()
        )
        head += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="utterance.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        )
        body = head.encode() + wav.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return str(json.load(res).get("text") or "")

    return _transcribe


class DuplexRuntime:
    """Thread-safe coordinator around a single Gemma 4 KV cache and `DuplexSession`."""

    def __init__(
        self,
        engine_or_factory: EngineOrFactory,
        asr_fn: AsrFn | None = None,
        session_cfg: SessionConfig | None = None,
        probe: OptionCProbe | None = None,
        guard_cfg: GuardConfig | None = None,
        backchannel_enabled: bool = True,
        backchannel_phrases: tuple[str, ...] = DEFAULT_BACKCHANNEL_PHRASES,
        backchannel_wav_dir: str | Path | None = None,
        backchannel_mode: str = "dynamic",
        backchannel_max_tokens: int = 24,
        proactive_cfg: ProactiveConfig | None = None,
        memory_summary_enabled: bool = True,
        memory_summary_max_tokens: int = 112,
        input_agc_enabled: bool = False,
        tts_pipeline: TtsPipeline | None = None,
        substep_peek: bool = False,
        tts_default_speed: float = 1.0,
    ) -> None:
        if backchannel_mode not in ("dynamic", "static"):
            raise ValueError(f"backchannel_mode must be 'dynamic' or 'static', got {backchannel_mode!r}")
        self.guard_cfg = guard_cfg or GuardConfig()
        self.guard_counts: Counter[str] = Counter()
        self._engine_or_factory = engine_or_factory
        self._engine: AudioEngineLike | None = None if callable(engine_or_factory) else engine_or_factory
        self.asr_fn = asr_fn
        self.probe = probe
        self.backchannel_enabled = bool(backchannel_enabled)
        self.backchannel_phrases = tuple(p for p in backchannel_phrases if p)
        self.backchannel_wav_dir = Path(backchannel_wav_dir) if backchannel_wav_dir is not None else None
        self.backchannel_mode = backchannel_mode
        self.backchannel_max_tokens = int(backchannel_max_tokens)
        self.proactive_cfg = proactive_cfg or ProactiveConfig()
        self.memory_summary_enabled = bool(memory_summary_enabled)
        self.memory_summary_max_tokens = max(32, int(memory_summary_max_tokens))
        self.input_agc_enabled = bool(input_agc_enabled)
        self.tts_pipeline = tts_pipeline
        self.substep_peek = bool(substep_peek)
        self.tts_default_speed = float(tts_default_speed)
        if session_cfg is None:
            session_cfg = SessionConfig(**probe.session_config_overrides()) if probe else SessionConfig()
        self.session_cfg = session_cfg
        self.kv_lock = threading.Lock()
        self.session: DuplexSession | None = None
        self.asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tofu-asr")

    def ensure_ready(self) -> AudioEngineLike:
        with self.kv_lock:
            if self._engine is None:
                assert callable(self._engine_or_factory)
                self._engine = self._engine_or_factory()
            if self.session is None:
                self.session = DuplexSession(self._engine, cfg=self.session_cfg, probe=self.probe, substep_peek=self.substep_peek)
                self.session.start()
            return self._engine

    def close(self) -> None:
        self.asr_executor.shutdown(wait=False)
        if self.tts_pipeline is not None:
            self.tts_pipeline.close()
        with self.kv_lock:
            if self._engine is not None and hasattr(self._engine, "close"):
                self._engine.close()

    def wait_for_first_clause_gpu(self) -> float:
        if self.tts_pipeline is None:
            return 0.0
        return self.tts_pipeline.wait_for_first_clause_gpu()

    def backchannel_wav_names(self) -> list[str]:
        if self.backchannel_wav_dir is None or not self.backchannel_wav_dir.is_dir():
            return []
        return sorted(p.name for p in self.backchannel_wav_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")

    def health_info(self) -> dict[str, Any]:
        eng = self.ensure_ready()
        cfg = getattr(eng, "cfg", None)
        return {
            "status": "ok",
            "ready": True,
            "version": "0.9.4",
            "mode": "option_c" if self.probe is not None else "control_token",
            "model": str(getattr(cfg, "model_path", "unknown")),
            "n_ctx": int(getattr(cfg, "n_ctx", 0)),
            "vocab_size": int(getattr(eng, "vocab_size", 0)),
            "tokenizer_status": getattr(eng, "tokenizer_status", None),
            "guard_counts": dict(self.guard_counts),
            "quarantined_turns": self.session.quarantined_turns if self.session is not None else 0,
            "probe_bundle": self.probe.bundle_dir.name if self.probe is not None else None,
            "backchannel_enabled": bool(
                self.backchannel_enabled and self.probe is not None and getattr(self.probe, "has_backchannel", False)
            ),
            "backchannel_mode": self.backchannel_mode,
            "backchannel_audio_count": len(self.backchannel_wav_names()),
            "continuation_enabled": bool(self.proactive_cfg.continuation_enabled),
            "initiative_enabled": bool(self.proactive_cfg.initiative_enabled),
            "memory_summary_enabled": bool(self.memory_summary_enabled),
            "input_agc_enabled": bool(self.input_agc_enabled),
            "tts_backend": getattr(self.tts_pipeline.backend, "name", None) if self.tts_pipeline is not None else None,
            "tts_first_clause_steps": (
                getattr(self.tts_pipeline.backend, "first_clause_steps", None) if self.tts_pipeline is not None else None
            ),
            "tts_shares_gpu": bool(self.tts_pipeline.shares_gpu) if self.tts_pipeline is not None else False,
            "substep_peek": bool(self.substep_peek),
        }

    def recover(self, during: str) -> None:
        """Rebuild the session after a failed decode, keeping recent text turns. Caller holds `kv_lock`."""
        assert self.session is not None
        logger.warning("GUARD recovery during=%s: rebuilding the session", during, exc_info=True)
        self.guard_counts["recovery"] += 1
        # Why drop audio-only turns: replaying their frames is what fills the context.
        keep = self.guard_cfg.recovery_history_turns
        text_turns = self.session.text_history()
        try:
            self.session.history = text_turns[-keep:] if keep else []
            self.session.start()
        except (RuntimeError, ValueError):
            self.session.history = []
            self.session.start()

    def run_recovering(self, during: str, work: Callable[[], Any]) -> tuple[Any, bool]:
        """Run KV work under the lock; on a failed decode return `(None, True)` with a fresh session."""
        with self.kv_lock:
            try:
                return work(), False
            except (RuntimeError, ValueError):
                self.recover(during)
                return None, True

    def run_judge(self, req: JudgeRequest) -> JudgeResponse:
        self.ensure_ready()
        with self.kv_lock:
            assert self.session is not None
            if req.system_text is not None:
                self.session.system_text = req.system_text
            if req.history is not None:
                self.session.history = _parse_history(req.history)
            prompt_text = req.user_text
            if req.thought:
                prompt_text = f"[思考メモ] {req.thought.strip()}\n\n{req.user_text}"
            try:
                res = self.session.generate_text_turn(prompt_text)
            except (RuntimeError, ValueError):
                self.recover("judge")
                try:
                    res = self.session.generate_text_turn(prompt_text)
                except (RuntimeError, ValueError):
                    self.recover("judge_retry")  # the request itself does not fit: stay usable
                    raise
            text = res.text
            return JudgeResponse(
                text=text,
                skipped=text.strip().startswith("[skip]"),
                token_ids=list(res.token_ids),
                stopped_reason=res.stopped_reason,
            )


def create_app(
    engine_factory_or_engine: EngineOrFactory,
    asr_fn: AsrFn | None = None,
    session_cfg: SessionConfig | None = None,
    probe: OptionCProbe | None = None,
    guard_cfg: GuardConfig | None = None,
    stream_reply: bool = False,
    tts_url: str | None = DEFAULT_TTS_URL,
    log_dir: str | Path | None = None,
    replace_history_with_asr: bool = False,
    backchannel_enabled: bool = True,
    backchannel_phrases: tuple[str, ...] = DEFAULT_BACKCHANNEL_PHRASES,
    backchannel_wav_dir: str | Path | None = None,
    backchannel_mode: str = "dynamic",
    backchannel_max_tokens: int = 24,
    proactive_cfg: ProactiveConfig | None = None,
    trim_tts_silence: bool = True,
    input_agc: bool = False,
    memory_summary_enabled: bool = True,
    memory_summary_max_tokens: int = 112,
    substep_peek: bool = False,
    tts_backend_kind: str = "irodori",
    tts_voice: str = "tofu",
    tts_model: str = "tts-1",
    tts_speaker: int = 1,
    tts_steps: int = 4,
    tts_first_clause_steps: int = 4,
    tts_shares_gpu: bool = True,
    tts_default_speed: float = 1.0,
) -> FastAPI:
    """Create the clean-room FastAPI application for `tofu-duplex` (`:8083`).

    `probe` selects Option C; without it decisions are control tokens. `stream_reply` sends a voice
    reply while it is written instead of after its end. `log_dir` records the run there; without it no
    file is written. An empty or `None` `tts_url` disables TTS: `/health` reports `tts_enabled: false`
    and `/v1/tts` answers 503 at once. `transcript.ready` is always sent for the screen; the transcript
    replaces the audio in the model's history only with `replace_history_with_asr`.
    """
    tts_enabled = bool(tts_url)
    tts_pipeline = None
    if tts_enabled:
        tts_backend = create_tts_backend(
            tts_backend_kind,
            tts_url or "",
            voice=tts_voice,
            model=tts_model,
            speaker=tts_speaker,
            default_steps=tts_steps,
            first_clause_steps=tts_first_clause_steps,
        )
        tts_pipeline = TtsPipeline(
            tts_backend,
            trim_silence=trim_tts_silence,
            pre_roll_ms=20.0,
            post_roll_ms=210.0,
            comma_post_roll_ms=100.0,
            sentence_post_roll_ms=210.0,
            fade_in_ms=4.0,
            fade_out_ms=10.0,
            shares_gpu=tts_shares_gpu,
        )
    if proactive_cfg is None:
        # Why explicit: the serving default must stay capped at one initiative like the CLI.
        proactive_cfg = ProactiveConfig(max_consecutive_initiatives=1)
    runtime = DuplexRuntime(
        engine_factory_or_engine,
        asr_fn=asr_fn,
        session_cfg=session_cfg,
        probe=probe,
        guard_cfg=guard_cfg,
        backchannel_enabled=backchannel_enabled,
        backchannel_phrases=backchannel_phrases,
        backchannel_wav_dir=backchannel_wav_dir,
        backchannel_mode=backchannel_mode,
        backchannel_max_tokens=backchannel_max_tokens,
        proactive_cfg=proactive_cfg,
        memory_summary_enabled=memory_summary_enabled,
        memory_summary_max_tokens=memory_summary_max_tokens,
        input_agc_enabled=input_agc,
        tts_pipeline=tts_pipeline,
        substep_peek=substep_peek,
        tts_default_speed=tts_default_speed,
    )

    recorder = SessionRecorder(log_dir) if log_dir is not None else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.ensure_ready()
        try:
            yield
        finally:
            runtime.close()
            if recorder:
                recorder.close()

    app = FastAPI(title="tofu-duplex", version="0.9.4", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/health")
    async def get_health() -> dict[str, Any]:
        return {**await asyncio.to_thread(runtime.health_info), "tts_enabled": tts_enabled}

    @app.get("/v1/backchannel/{filename}")
    async def get_backchannel_wav(filename: str) -> FileResponse:
        root = runtime.backchannel_wav_dir
        if root is None or Path(filename).name != filename or Path(filename).suffix.lower() != ".wav":
            raise HTTPException(status_code=404, detail="backchannel audio not found")
        root_resolved = root.resolve()
        path = (root_resolved / filename).resolve()
        if not path.is_file() or not path.is_relative_to(root_resolved):
            raise HTTPException(status_code=404, detail="backchannel audio not found")
        return FileResponse(path, media_type="audio/wav")

    @app.get("/")
    @app.get("/talk")
    async def get_talk() -> FileResponse:
        return FileResponse(TALK_UI_PATH, media_type="text/html; charset=utf-8")

    @app.get("/v1/talk/default-prompt")
    async def get_default_prompt() -> PlainTextResponse:
        return PlainTextResponse(DEFAULT_TALK_PROMPT)

    @app.post("/v1/tts")
    async def post_tts(req: TtsRequest) -> Response:
        # Why 503 at once: with no TTS server behind it the UI would otherwise fail on every turn.
        if not tts_enabled:
            raise HTTPException(status_code=503, detail="TTS is disabled")
        text, instructions = prepare_speech(
            req.text,
            motions=req.motions or (),
            instructions=req.instructions,
            keep_voice_tags=True,
            apply_readings=True,
        )
        started = time.monotonic()

        def _record(status: int, wav: bytes | None = None, cache_hit: bool = False) -> None:
            if recorder:
                recorder.event(
                    "tts",
                    text=req.text,
                    spoken_text=text,
                    instructions=instructions,
                    motions=req.motions or [],
                    speed=req.speed,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                    status=status,
                    cache_hit=cache_hit,
                    wav_file=recorder.tts_wav(wav) if wav is not None else None,
                    wav_bytes=len(wav) if wav is not None else 0,
                )

        if not text:
            _record(204)
            return Response(status_code=204)
        try:
            assert runtime.tts_pipeline is not None
            result = await asyncio.to_thread(
                runtime.tts_pipeline.synthesize,
                req.text,
                speed=req.speed,
                steps=req.steps,
                motions=tuple(req.motions or ()),
                instructions=req.instructions,
                is_first_clause=req.is_first_clause,
                clause_index=req.clause_index,
            )
        except (urllib.error.URLError, OSError) as exc:
            _record(502)
            raise HTTPException(status_code=502, detail=f"TTS server failed: {exc}") from exc
        if result is None or not result.wav_bytes:
            _record(204)
            return Response(status_code=204)
        _record(200, result.wav_bytes, cache_hit=result.cache_hit)
        return Response(content=result.wav_bytes, media_type="audio/wav")

    @app.post("/v1/judge", response_model=JudgeResponse)
    async def post_judge(req: JudgeRequest) -> JudgeResponse:
        if not req.user_text.strip():
            raise HTTPException(status_code=400, detail="user_text must not be empty")
        return await asyncio.to_thread(runtime.run_judge, req)

    @app.websocket("/v1/duplex")
    async def ws_duplex(websocket: WebSocket) -> None:
        await websocket.accept()
        runtime.ensure_ready()
        pcm_format = "int16"
        pcm_buf = np.zeros(0, dtype=np.float32)
        half_step_chunk: np.ndarray | None = None
        in_gen_pcm_queue: list[np.ndarray] = []
        in_gen_pcm_lock = threading.Lock()
        active_asr_tasks: set[asyncio.Task[None]] = set()
        ws_send_lock = asyncio.Lock()
        deferred: deque[Any] = deque()  # received during generation, handled after it
        recv_task: asyncio.Task[Any] | None = None
        yield_sent = False
        playback_id: str | None = None  # what the client is playing while the session is `playing`
        cut_off_id: str | None = None  # a streamed reply P0-3 stopped, waiting for what was heard of it
        utterance_ids = itertools.count(1)
        # Why not tick_scale=2 with substep_peek: `guard.decide` still runs once per 240 ms full step,
        # so scaling ticks doubled every wall-clock threshold (silence 1.44 s became 2.88 s).
        guard = ListeningGuard(runtime.guard_cfg, tick_scale=1)
        wire_samples = SUBSTEP_SAMPLES if runtime.substep_peek else STEP_SAMPLES
        client_tts_speed = float(runtime.tts_default_speed)
        input_agc_proc = StreamingAGC(enabled=input_agc)
        conn = recorder.new_connection() if recorder else 0
        wav_files = runtime.backchannel_wav_names()
        bc_idx = 0
        recent_backchannels: deque[str] = deque(maxlen=4)
        proactive = ProactiveController(runtime.proactive_cfg)
        last_full_reply = ""
        close_info: dict[str, Any] = {}

        def _log(event_type: str, /, **fields: Any) -> None:
            if recorder:
                recorder.event(event_type, conn=conn, **fields)

        def _record_mic(samples: np.ndarray) -> None:
            if recorder and samples.size:
                recorder.mic(conn, samples)

        def _decode_input_pcm(data: bytes) -> np.ndarray:
            samples = _decode_pcm_bytes(data, pcm_format)
            if samples.size and input_agc_proc.enabled:
                return input_agc_proc.process(samples)
            return samples

        def _client_metric(data: dict[str, Any]) -> None:
            _log("client.metric", **{k: v for k, v in data.items() if k not in ("type", "conn")})

        def _client_config(data: dict[str, Any]) -> None:
            nonlocal client_tts_speed
            value = data.get("tts_speed")
            speed = None
            if not isinstance(value, bool) and isinstance(value, (int, float)):
                try:
                    speed = float(value)
                except (OverflowError, ValueError):
                    speed = None
            if speed is None or not np.isfinite(speed):
                _log("client.config", accepted=False, tts_speed=client_tts_speed, requested_tts_speed=value)
                return
            client_tts_speed = min(2.0, max(0.5, speed))
            _log("client.config", accepted=True, tts_speed=client_tts_speed, requested_tts_speed=value)

        async def _send_json(payload: dict[str, Any]) -> None:
            # Why before the send: the record must survive a client that is already gone.
            if payload["type"] in ("clause", "yield", "session.recovered", "transcript.ready", "asr.error"):
                _log(payload["type"], **{k: v for k, v in payload.items() if k != "type"})
            async with ws_send_lock:
                await websocket.send_text(json.dumps(payload, ensure_ascii=False))

        async def _run_async_asr(
            audio_arr: np.ndarray, turn: asyncio.Future[int | None], utterance_id: int
        ) -> None:
            assert runtime.asr_fn is not None
            loop = asyncio.get_running_loop()
            try:
                transcript = await loop.run_in_executor(runtime.asr_executor, runtime.asr_fn, audio_arr)
                clean = (transcript or "").strip()
                if not clean:
                    return
                turn_id = await turn

                def _replace() -> bool:
                    with runtime.kv_lock:
                        assert runtime.session is not None
                        if turn_id is None:
                            return False
                        # Why keep the audio by default: text in place of past audio, next to a prompt with
                        # signal wording, made the model call every new utterance noise.
                        if not replace_history_with_asr:
                            runtime.session.note_asr_text(turn_id, clean)
                            return False
                        return runtime.session.replace_user_audio_with_asr(turn_id, clean)

                replaced = await asyncio.to_thread(_replace)
                await _send_json(
                    {"type": "transcript.ready", "text": clean, "replaced": replaced, "utterance_id": utterance_id}
                )
            except Exception as exc:
                await _send_json({"type": "asr.error", "message": str(exc)})

        def _spawn_asr(audio_arr: np.ndarray, turn: asyncio.Future[int | None], utterance_id: int) -> None:
            if runtime.asr_fn is None or audio_arr.size == 0:
                return
            task = asyncio.create_task(_run_async_asr(audio_arr, turn, utterance_id))
            active_asr_tasks.add(task)
            task.add_done_callback(active_asr_tasks.discard)

        async def _recovered(during: str) -> None:
            """The session was rebuilt: forget what was pending on the old one and say so."""
            nonlocal pcm_buf, half_step_chunk, yield_sent, playback_id, cut_off_id, last_full_reply
            pcm_buf = np.zeros(0, dtype=np.float32)
            half_step_chunk = None
            yield_sent = False
            playback_id = None
            cut_off_id = None
            last_full_reply = ""
            recent_backchannels.clear()
            proactive.reset()
            guard.reset()
            await _send_json({"type": "session.recovered", "during": during})

        in_gen_voiced = True  # whether the PCM last popped mid-generation holds any sound

        def _pop_in_gen_pcm() -> np.ndarray | None:
            """Hand whole 240 ms steps to the P0-3 probe; a partial step stays queued."""
            nonlocal in_gen_voiced
            with in_gen_pcm_lock:
                if not in_gen_pcm_queue:
                    return None
                arr = np.concatenate(in_gen_pcm_queue)
                in_gen_pcm_queue.clear()
                usable = arr.size - arr.size % STEP_SAMPLES
                if usable < arr.size:
                    in_gen_pcm_queue.append(arr[usable:])
                guard_samples = max(1, STEP_SAMPLES // guard.tick_scale)
                silent = []
                for start in range(0, usable, STEP_SAMPLES):
                    step_arr = arr[start : start + STEP_SAMPLES]
                    silent.extend(
                        guard.observe(step_arr[sub : sub + guard_samples])
                        for sub in range(0, step_arr.size, guard_samples)
                    )
                in_gen_voiced = not all(silent)
                return arr[:usable] if usable else None

        async def _next_message() -> Any:
            nonlocal recv_task
            if deferred:
                return deferred.popleft()
            task, recv_task = recv_task, None
            return await (task if task is not None else websocket.receive())

        async def _run_while_receiving(work: Callable[[], Any]) -> Any:
            """Run blocking generation while still reading the socket, so that PCM reaches P0-3."""
            nonlocal recv_task
            job = asyncio.ensure_future(asyncio.to_thread(work))
            while not job.done():
                if recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive())
                await asyncio.wait({job, recv_task}, return_when=asyncio.FIRST_COMPLETED)
                if not recv_task.done():
                    continue
                msg = recv_task.result()
                recv_task = None
                # Once a control message is waiting, later audio queues behind it to keep the order.
                if msg.get("bytes") and not deferred:
                    samples = _decode_input_pcm(msg["bytes"])
                    _record_mic(samples)
                    with in_gen_pcm_lock:
                        in_gen_pcm_queue.append(samples)
                    continue
                # Why not defer config/metric: a waiting control message holds back the audio P0-3 needs.
                text = msg.get("text")
                if isinstance(text, str) and ('"client.metric"' in text or '"client.config"' in text):
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError:
                        data = None
                    if isinstance(data, dict):
                        if data.get("type") == "client.metric":
                            _client_metric(data)
                            continue
                        if data.get("type") == "client.config":
                            _client_config(data)
                            continue
                deferred.append(msg)
                if msg.get("type") == "websocket.disconnect":
                    break
            return await job

        def _prepare_clause(
            raw_clause: str,
            scope_carrier: ScopeCarrier,
            pending_motions: list[str],
        ) -> tuple[str, list[str]] | None:
            carried = scope_carrier.carry(raw_clause)
            no_avatar, extracted = extract_avatar_tags(carried)
            motions = [*pending_motions, *extracted]
            if not any(ch.isalnum() for ch in strip_all_tags(no_avatar)) and motions:
                pending_motions[:] = motions
                return None
            pending_motions.clear()
            return carried, motions

        async def _emit_clause(
            raw_clause: str,
            index: int,
            extra: dict[str, Any],
            scope_carrier: ScopeCarrier,
            pending_motions: list[str],
        ) -> int:
            prepared = _prepare_clause(raw_clause, scope_carrier, pending_motions)
            if prepared is None:
                return index
            carried, motions = prepared
            if index == 0 and runtime.tts_pipeline is not None:
                runtime.tts_pipeline.prefetch_first_clause(
                    carried,
                    speed=client_tts_speed,
                    motions=tuple(motions),
                )
            payload: dict[str, Any] = {"type": "clause", "index": index, "text": carried, **extra}
            if motions:
                payload["motions"] = motions
            await _send_json(payload)
            return index + 1

        async def _forward_stream(
            pieces: asyncio.Queue[str | None],
            cutter: SentenceCutter,
            ids: dict[str, Any],
            sent: list[str],
            scope_carrier: ScopeCarrier,
            pending_motions: list[str],
        ) -> int:
            """Send each piece as it is decoded, and each sentence as it closes; return the next clause index."""
            index = 0
            alive = True
            while (piece := await pieces.get()) is not None:
                sent.append(piece)
                if not alive:
                    continue
                try:
                    await _send_json({"type": "reply.delta", "delta": piece, **ids})
                    for clause in cutter.push(piece):
                        index = await _emit_clause(clause, index, ids, scope_carrier, pending_motions)
                except (WebSocketDisconnect, RuntimeError):
                    alive = False  # the disconnect is handled after the generation
            return index

        async def _reply(audio_tokens: int, utt_arr: np.ndarray) -> None:
            await _voice_reply(audio_tokens=audio_tokens, utt_arr=utt_arr, proactive_kind=None)

        async def _proactive_reply(kind: str) -> None:
            await _voice_reply(audio_tokens=0, utt_arr=None, proactive_kind=kind)

        async def _voice_reply(audio_tokens: int, utt_arr: np.ndarray | None, proactive_kind: str | None) -> None:
            nonlocal pcm_buf, half_step_chunk, yield_sent, playback_id, cut_off_id, last_full_reply
            half_step_chunk = None
            recent_backchannels.clear()
            proactive.on_reply_started(proactive_kind=proactive_kind)
            loop = asyncio.get_running_loop()
            turn: asyncio.Future[int | None] = loop.create_future()
            utterance_id = next(utterance_ids)
            cut_off_id = None
            pieces: asyncio.Queue[str | None] = asyncio.Queue()
            cutter = SentenceCutter()
            scope_carrier = ScopeCarrier()
            pending_motions: list[str] = []
            prefetch_cutter = SentenceCutter()
            prefetch_scope_carrier = ScopeCarrier()
            prefetch_pending_motions: list[str] = []
            prefetch_done = False
            stream_ids = {"utterance_id": utterance_id, "playback_id": f"u{utterance_id}"}
            sent: list[str] = []

            def _prefetch_first_clause(piece: str) -> None:
                nonlocal prefetch_done
                if prefetch_done or not stream_reply or runtime.tts_pipeline is None:
                    return
                for raw_clause in prefetch_cutter.push(piece):
                    prepared = _prepare_clause(raw_clause, prefetch_scope_carrier, prefetch_pending_motions)
                    if prepared is None:
                        continue
                    carried, motions = prepared
                    runtime.tts_pipeline.prefetch_first_clause(
                        carried,
                        speed=client_tts_speed,
                        motions=tuple(motions),
                    )
                    prefetch_done = True
                    break

            def _on_stream_token(piece: str) -> None:
                _prefetch_first_clause(piece)
                loop.call_soon_threadsafe(pieces.put_nowait, piece)
            if utt_arr is not None:
                _spawn_asr(utt_arr, turn, utterance_id)
            clauses: list[str] = []
            instruction = CONTINUATION_GEN_INSTRUCTION if proactive_kind == "continuation" else INITIATIVE_GEN_INSTRUCTION
            user_turn_text = (
                None
                if proactive_kind is None
                else "（続き）" if proactive_kind == "continuation" else "（沈黙）"
            )
            reason_fields = {"reason": proactive_kind} if proactive_kind is not None else {}

            def _generate_sync() -> tuple[Any, int | None]:
                assert runtime.session is not None
                user_toks = None if proactive_kind is not None else audio_tokens or (utt_arr.size // AUDIO_FRAME_SAMPLES)
                if proactive_kind is not None:
                    gen_res = runtime.session.generate_proactive_reply(
                        instruction,
                        on_clause=clauses.append,
                        pop_incoming_pcm=_pop_in_gen_pcm,
                        on_token=_on_stream_token if stream_reply else None,
                        probe_gate=(lambda _pcm: in_gen_voiced) if runtime.guard_cfg.in_gen_silence_skip else None,
                        on_first_clause_wait=runtime.wait_for_first_clause_gpu,
                    )
                else:
                    gen_res = runtime.session.generate_reply(
                        on_clause=clauses.append,
                        pop_incoming_pcm=_pop_in_gen_pcm,
                        on_token=_on_stream_token if stream_reply else None,
                        probe_gate=(lambda _pcm: in_gen_voiced) if runtime.guard_cfg.in_gen_silence_skip else None,
                        on_first_clause_wait=runtime.wait_for_first_clause_gpu,
                    )
                if gen_res.interrupted:
                    # Nothing is recorded as heard here: a streaming client reports what it played with
                    # `playback.stopped`, and without streaming no clause has been sent yet.
                    runtime.session.transition_playing_to_listening(
                        spoken_prefix="",
                        triggered_by_yield=True,
                        interrupted_user_text=user_turn_text,
                        interrupted_user_audio_n_tokens=user_toks,
                    )
                else:
                    clean = gen_res.text.strip()
                    if proactive_kind is not None and (not clean or clean.startswith("[skip]")):
                        runtime.session.reopen_listening()
                    else:
                        runtime.session.enter_playing(
                            user_turn_text=user_turn_text,
                            user_audio_n_tokens=user_toks,
                            ai_text=gen_res.text,
                        )
                return gen_res, runtime.session.committed_turn_id

            # Audio already received but not yet stepped also arrived after the end of the turn.
            with in_gen_pcm_lock:
                in_gen_pcm_queue.clear()
                in_gen_pcm_queue.append(pcm_buf)
            turn_id: int | None = None
            guard.reset()
            forward: asyncio.Task[int] | None = None
            clause_index = 0
            _log("reply.start", **stream_ids, **reason_fields)
            started = time.monotonic()
            if stream_reply:
                await _send_json({"type": "reply.start", **stream_ids, **reason_fields})
                forward = asyncio.create_task(
                    _forward_stream(pieces, cutter, stream_ids, sent, scope_carrier, pending_motions)
                )
            try:
                result, recovered = await _run_while_receiving(
                    lambda: runtime.run_recovering("reply", _generate_sync)
                )
                gen_res, turn_id = result if not recovered else (None, None)
                if gen_res is not None:
                    _log(
                        "reply.done",
                        **stream_ids,
                        **reason_fields,
                        text=gen_res.text,
                        stopped_reason=gen_res.stopped_reason,
                        interrupted=gen_res.interrupted,
                        gen_ms=round((time.monotonic() - started) * 1000),
                    )
            finally:
                if runtime.tts_pipeline is not None:
                    runtime.tts_pipeline.gpu_gate.cancel_all()
                turn.set_result(turn_id)
                if forward is not None:
                    # Every piece was queued before the generation job resolved.
                    pieces.put_nowait(None)
                    clause_index = await forward
            # Not reset: what arrived during the generation belongs to the playback or the next span.
            guard.pause()
            with in_gen_pcm_lock:
                pcm_buf = np.concatenate(in_gen_pcm_queue) if in_gen_pcm_queue else np.zeros(0, dtype=np.float32)
                in_gen_pcm_queue.clear()
            yield_sent = False

            if any(m.get("type") == "websocket.disconnect" for m in deferred):
                raise WebSocketDisconnect()
            if gen_res is None:
                await _recovered("reply")
                return
            if gen_res.interrupted:
                playback_id = None
                cut_off_id = f"u{utterance_id}" if sent else None
                await _send_json(
                    {
                        "type": "yield",
                        "reason": "in_gen_barge_in",
                        "text": gen_res.text,
                        "utterance_id": utterance_id,
                        **({"playback_id": cut_off_id} if cut_off_id else {}),
                    }
                )
                return
            clean_reply = gen_res.text.strip()
            empty_proactive = proactive_kind is not None and (not clean_reply or clean_reply.startswith("[skip]"))
            if empty_proactive:
                playback_id = None
                last_full_reply = ""
            else:
                last_full_reply = gen_res.text
                playback_id = f"u{utterance_id}"
            if stream_reply:
                for clause in cutter.flush():
                    clause_index = await _emit_clause(clause, clause_index, stream_ids, scope_carrier, pending_motions)
            else:
                for clause in clauses:
                    clause_index = await _emit_clause(
                        clause, clause_index, {"utterance_id": utterance_id}, scope_carrier, pending_motions
                    )
            await _send_json(
                {
                    "type": "reply.done",
                    "text": gen_res.text,
                    "stopped_reason": gen_res.stopped_reason,
                    "utterance_id": utterance_id,
                    **reason_fields,
                }
            )

        try:
            while True:
                msg = await _next_message()
                if msg.get("type") == "websocket.disconnect":
                    close_info = {"code": msg.get("code"), "reason": msg.get("reason")}
                    break

                if msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    mtype = str(data.get("type") or "")
                    if mtype == "client.metric":
                        _client_metric(data)
                        continue
                    if mtype == "client.config":
                        _client_config(data)
                        continue
                    if mtype in ("session.start", "session.config"):
                        pcm_format = str(data.get("pcm_format") or pcm_format)
                        sys_txt = str(data.get("system_text") or "")
                        hist = _parse_history(data.get("history"))
                        constraints = data.get("audio_constraints")
                        _log(
                            mtype,
                            system_text_len=len(sys_txt),
                            system_text_head=sys_txt[:200],
                            pcm_format=pcm_format,
                            history_turns=len(hist),
                            **({"audio_constraints": constraints} if isinstance(constraints, dict) else {}),
                        )

                        def _start_sess() -> None:
                            assert runtime.session is not None
                            runtime.session.reset_memory()
                            runtime.session.system_text = sys_txt
                            runtime.session.history = hist
                            runtime.session.start()

                        await asyncio.to_thread(runtime.run_recovering, "session.start", _start_sess)
                        pcm_buf = np.zeros(0, dtype=np.float32)
                        half_step_chunk = None
                        yield_sent = False
                        playback_id = None
                        cut_off_id = None
                        last_full_reply = ""
                        recent_backchannels.clear()
                        proactive.reset()
                        guard.reset()
                        await _send_json(
                            {
                                "type": "session.ready",
                                "sample_rate": 16000,
                                "step_frames": STEP_FRAMES,
                                "step_samples": wire_samples,
                                "substep_peek": runtime.substep_peek,
                                "pcm_format": pcm_format,
                            }
                        )
                    elif mtype == "playback.started":
                        # A text turn (`/v1/judge`) is about to be heard: listen over it, so it can be yielded.
                        user_text = str(data.get("userText") or data.get("user_text") or "")
                        ai_text = str(data.get("text") or "")
                        wanted = str(data.get("playback_id") or "")

                        def _announce() -> bool:
                            assert runtime.session is not None
                            # Why not enter playback over the user's speech: it would be dropped unanswered.
                            if runtime.session.playing or runtime.session.speech_seen_in_span:
                                return False
                            runtime.session.enter_playing(
                                user_turn_text=user_text, user_audio_n_tokens=None, ai_text=ai_text
                            )
                            return True

                        accepted, recovered = await asyncio.to_thread(
                            runtime.run_recovering, "playback.started", _announce
                        )
                        if recovered:
                            await _recovered("playback.started")
                        if accepted:
                            playback_id = wanted or None
                            cut_off_id = None
                            yield_sent = False
                            guard.reset()
                        _log("playback.started", playback_id=wanted, text=ai_text, userText=user_text, accepted=accepted)
                        await _send_json(
                            {"type": "playback.accepted" if accepted else "playback.rejected", "playback_id": wanted}
                        )
                    elif mtype == "playback.stopped":
                        recent_backchannels.clear()
                        stopped_id = str(data.get("playback_id") or "")
                        _log(
                            "playback.stopped",
                            playback_id=stopped_id,
                            spokenPrefix=str(data.get("spokenPrefix") or data.get("spoken_prefix") or ""),
                            triggeredByYield=bool(data.get("triggeredByYield") or data.get("triggered_by_yield")),
                        )
                        spoken = str(data.get("spokenPrefix") or data.get("spoken_prefix") or "")
                        by_yield = bool(data.get("triggeredByYield") or data.get("triggered_by_yield") or False)
                        if stopped_id and stopped_id == cut_off_id:
                            cut_off_id = None
                            heard_part = spoken

                            def _amend() -> tuple[bool, bool]:
                                assert runtime.session is not None
                                amended = runtime.session.amend_interrupted_reply(heard_part)
                                return amended, bool(runtime.session.recent_dialogue_turns(1))

                            amended_result, recovered = await asyncio.to_thread(
                                runtime.run_recovering, "playback.stopped", _amend
                            )
                            if recovered:
                                await _recovered("playback.stopped")
                            else:
                                _amended, has_hist = amended_result
                                interrupted = by_yield or (
                                    bool(last_full_reply.strip()) and len(spoken.strip()) < len(last_full_reply.strip())
                                )
                                proactive.on_playback_stopped(
                                    triggered_by_yield=by_yield,
                                    interrupted=interrupted,
                                    has_history=has_hist,
                                )
                                last_full_reply = ""
                            await _send_json({"type": "listening.resumed", "carryover_tokens": 0})
                            continue
                        if stopped_id and stopped_id != playback_id:
                            # A stop for a playback that is already over must not end the current one.
                            await _send_json({"type": "listening.resumed", "carryover_tokens": 0})
                            continue
                        def _resume() -> tuple[int, bool, bool]:
                            assert runtime.session is not None
                            carried = runtime.session.transition_playing_to_listening(
                                spoken_prefix=spoken,
                                triggered_by_yield=by_yield,
                            )
                            return (
                                carried,
                                runtime.session.speech_seen_in_span,
                                bool(runtime.session.recent_dialogue_turns(1)),
                            )

                        resumed, recovered = await asyncio.to_thread(
                            runtime.run_recovering, "playback.stopped", _resume
                        )
                        half_step_chunk = None
                        yield_sent = False
                        playback_id = None
                        carry_toks, speech_carried, has_hist = (0, False, False) if recovered else resumed
                        if not recovered:
                            interrupted = by_yield or (
                                bool(last_full_reply.strip()) and len(spoken.strip()) < len(last_full_reply.strip())
                            )
                            proactive.on_playback_stopped(
                                triggered_by_yield=by_yield,
                                interrupted=interrupted,
                                has_history=has_hist,
                            )
                            last_full_reply = ""
                        # Why forget `heard` when no PCM is carried over: it would still hold the backchannel
                        # heard during the reply, and the silence guard would answer it. Carried PCM that
                        # the session did not latch (a run that has not reached its onset yet) keeps its
                        # voiced run, so the next voiced tick can complete it.
                        if speech_carried:
                            guard.pause()
                        elif carry_toks:
                            guard.pause(keep_heard=False)
                        else:
                            guard.reset()
                        if recovered:
                            await _recovered("playback.stopped")
                        _log(
                            "listening.resumed",
                            carryover_tokens=carry_toks or 0,
                            speech_carried=bool(speech_carried),
                            guard_state=guard.state(),
                        )
                        await _send_json({"type": "listening.resumed", "carryover_tokens": carry_toks or 0})
                    continue

                raw_bytes = msg.get("bytes")
                if not raw_bytes:
                    continue
                samples = _decode_input_pcm(raw_bytes)
                if samples.size == 0:
                    continue
                _record_mic(samples)
                pcm_buf = np.concatenate([pcm_buf, samples]) if pcm_buf.size else samples

                while pcm_buf.size >= wire_samples:
                    chunk = pcm_buf[:wire_samples].copy()
                    pcm_buf = pcm_buf[wire_samples:]

                    def _step_once() -> tuple[Any, bool, np.ndarray, str | None, dict[str, Any], bool, bool, int]:
                        nonlocal half_step_chunk
                        session = runtime.session
                        assert session is not None
                        if runtime.substep_peek and half_step_chunk is None:
                            # First 120 ms half-step: never advance 240 ms guard counters, and only
                            # allow early ACT_SPEAK peek when this 120 ms chunk is actually silent
                            # (prevents cutting off mid-word tails while still halving quiet eos wait).
                            half_silent = guard.is_silent_peek(chunk)
                            res = session.step_audio(
                                chunk,
                                force_decision=None,
                                auto=True,
                                veto_listen_if_unheard=False,
                                veto_speak=not half_silent,
                                substep_peek=True,
                            )
                            if res is None:
                                half_step_chunk = chunk
                                return (
                                    None,
                                    bool(session.playing),
                                    session.listening_pcm(),
                                    None,
                                    guard.state(),
                                    bool(session.speech_seen_in_span),
                                    bool(session.recent_dialogue_turns(1)),
                                    session.pending_memory_turns_count(),
                                )
                            return (
                                res,
                                bool(session.playing),
                                session.listening_pcm(),
                                None,
                                guard.state(),
                                bool(session.speech_seen_in_span),
                                bool(session.recent_dialogue_turns(1)),
                                session.pending_memory_turns_count(),
                            )

                        full_chunk = (
                            np.concatenate([half_step_chunk, chunk])
                            if (runtime.substep_peek and half_step_chunk is not None)
                            else chunk
                        )
                        half_step_chunk = None
                        force, name = guard.decide(
                            full_chunk,
                            playing=bool(session.playing),
                            speech_seen=session.speech_seen_in_span,
                            listening_seconds=session.listening_pcm().size / 16000.0,
                        )
                        # Why the session decides on both: only it may rewind its KV, and the guard
                        # state must never be used to rewrite what it has latched (P0-4).
                        res = session.step_audio(
                            chunk,
                            force_decision=force,
                            auto=True,
                            veto_listen_if_unheard=guard.silent_before_speech,
                            veto_speak=runtime.guard_cfg.hold_speak_on_voice and not guard.last_silent,
                            substep_peek=runtime.substep_peek,
                        )
                        if res is not None and res.dropped_idle:
                            guard.dropped_span(kept_ticks=session.cfg.idle_lookback_frames // STEP_FRAMES)
                        # A trigger is counted only when it overrode the probe.
                        if res is not None and res.muted:
                            name = "pre_speech_silence"
                            runtime.guard_counts[name] += 1
                        elif res is not None and res.speak_held:
                            name = "speak_hold"
                            runtime.guard_counts[name] += 1
                        elif res is None or force is None or res.raw_decision == force:
                            name = None
                        else:
                            runtime.guard_counts[name] += 1
                            # Why debug for playback silence: it overrides the probe on most silent ticks.
                            logger.log(
                                logging.DEBUG if name == "playing_silence" else logging.WARNING,
                                "GUARD %s: probe=%s forced=%s",
                                name,
                                CONTROL_NAMES.get(res.raw_decision),
                                CONTROL_NAMES[force],
                            )
                        return (
                            res,
                            bool(session.playing),
                            session.listening_pcm(),
                            name,
                            guard.state(),
                            bool(session.speech_seen_in_span),
                            bool(session.recent_dialogue_turns(1)),
                            session.pending_memory_turns_count(),
                        )

                    stepped, recovered = await asyncio.to_thread(runtime.run_recovering, "step", _step_once)
                    if recovered:
                        await _recovered("step")
                        break
                    probe_res, is_playing, utt_arr, guard_name, guard_state, speech_seen, has_dialogue, pending_mem = stepped
                    if probe_res is None:
                        continue

                    if recorder:
                        _log(
                            "decision",
                            decision=probe_res.decision,
                            name=CONTROL_NAMES.get(probe_res.decision, str(probe_res.decision)),
                            raw_decision=probe_res.raw_decision,
                            guard=guard_name,
                            playing=is_playing,
                            rms_dbfs=round(
                                20.0 * float(np.log10(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))) + 1e-12)), 1
                            ),
                            logits=probe_res.logits_summary,
                            audio_tokens=probe_res.audio_tokens_in_turn,
                            dropped_idle=probe_res.dropped_idle,
                            muted=probe_res.muted,
                            speak_held=probe_res.speak_held,
                            backchannel=bool(probe_res.backchannel),
                            backchannel_prob=round(float(probe_res.backchannel_prob), 4),
                            guard_state=guard_state,
                        )

                    await _send_json(
                        {
                            **({"guard": guard_name} if guard_name else {}),
                            "type": "decision",
                            "decision": probe_res.decision,
                            "name": CONTROL_NAMES.get(probe_res.decision, str(probe_res.decision)),
                            "raw_decision": probe_res.raw_decision,
                            "dropped_idle": probe_res.dropped_idle,
                            "fallback_speak": probe_res.fallback_speak,
                            "logits": probe_res.logits_summary,
                            "backchannel": bool(probe_res.backchannel),
                            "backchannel_prob": round(float(probe_res.backchannel_prob), 4),
                        }
                    )

                    if (
                        runtime.backchannel_enabled
                        and (not is_playing)
                        and probe_res.decision == ACT_LISTEN
                        and probe_res.backchannel
                        and (not probe_res.speak_held)
                        and (not probe_res.muted)
                        and (not probe_res.dropped_idle)
                    ):
                        phrase = ""
                        audio_url: str | None = None
                        dynamic = False
                        latency_ms: float | None = None

                        if runtime.backchannel_mode == "dynamic":
                            def _gen_bc() -> Any:
                                session = runtime.session
                                assert session is not None
                                return session.generate_live_backchannel(
                                    recent_phrases=tuple(recent_backchannels),
                                    max_tokens=runtime.backchannel_max_tokens,
                                    temperature=0.0,
                                )

                            gen_res, bc_recovered = await asyncio.to_thread(
                                runtime.run_recovering, "backchannel", _gen_bc
                            )
                            if bc_recovered:
                                await _recovered("backchannel")
                                break
                            generated = str(getattr(gen_res, "text", "") or "")
                            if generated:
                                phrase = generated
                                dynamic = True
                                latency_ms = getattr(gen_res, "latency_ms", None)
                                recent_backchannels.append(phrase)
                        else:
                            phrases = runtime.backchannel_phrases or ("うん",)
                            phrase = phrases[bc_idx % len(phrases)]
                            audio_url = f"/v1/backchannel/{wav_files[bc_idx % len(wav_files)]}" if wav_files else None
                            bc_idx += 1

                        if phrase:
                            prob = round(float(probe_res.backchannel_prob), 4)
                            if recorder:
                                _log(
                                    "backchannel",
                                    text=phrase,
                                    prob=prob,
                                    dynamic=dynamic,
                                    latency_ms=latency_ms,
                                    audio_url=audio_url,
                                )
                            payload = {
                                "type": "backchannel",
                                "text": phrase,
                                "prob": prob,
                                "dynamic": dynamic,
                                **({"latency_ms": latency_ms} if latency_ms is not None else {}),
                                **({"audio_url": audio_url} if audio_url is not None else {}),
                            }
                            await _send_json(payload)

                    if is_playing and probe_res.decision == ACT_YIELD:
                        # The session keeps listening until `playback.stopped`; ask for the stop once.
                        if not yield_sent:
                            yield_sent = True
                            await _send_json(
                                {"type": "yield", "reason": "playing_barge_in", "playback_id": playback_id}
                            )
                    elif not is_playing:
                        if probe_res.decision == ACT_SPEAK:
                            await _reply(probe_res.audio_tokens_in_turn, utt_arr)
                        else:
                            if (
                                runtime.memory_summary_enabled
                                and pending_mem > 0
                                and probe_res.decision == ACT_IDLE
                                and not speech_seen
                                and guard.quiet_run >= guard.ticks(2)
                                and not active_asr_tasks
                            ):
                                def _voice_arrived() -> bool:
                                    with in_gen_pcm_lock:
                                        if not in_gen_pcm_queue:
                                            return False
                                        arr = np.concatenate(in_gen_pcm_queue)
                                    if arr.size == 0:
                                        return False
                                    lvl = 20.0 * float(
                                        np.log10(np.sqrt(np.mean(np.square(arr, dtype=np.float64))) + 1e-12)
                                    )
                                    return lvl >= runtime.guard_cfg.silence_dbfs_min

                                def _summarize_sync() -> tuple[bool, str, float]:
                                    assert runtime.session is not None
                                    return runtime.session.update_memory_summary(
                                        max_tokens=runtime.memory_summary_max_tokens,
                                        should_abort=_voice_arrived,
                                    )

                                with in_gen_pcm_lock:
                                    in_gen_pcm_queue.clear()
                                mem_res, mem_recovered = await _run_while_receiving(
                                    lambda: runtime.run_recovering("memory_summary", _summarize_sync)
                                )
                                with in_gen_pcm_lock:
                                    if in_gen_pcm_queue:
                                        arrived = np.concatenate(in_gen_pcm_queue)
                                        in_gen_pcm_queue.clear()
                                        pcm_buf = (
                                            np.concatenate([pcm_buf, arrived]) if pcm_buf.size else arrived
                                        )
                                if any(m.get("type") == "websocket.disconnect" for m in deferred):
                                    raise WebSocketDisconnect()
                                if mem_recovered:
                                    await _recovered("memory_summary")
                                    break
                                if mem_res is not None:
                                    mem_updated, mem_text, mem_ms = mem_res
                                    if mem_updated:
                                        _log("memory.updated", summary=mem_text, latency_ms=round(mem_ms, 1))
                                        await _send_json(
                                            {
                                                "type": "memory.updated",
                                                "summary": mem_text,
                                                "latency_ms": round(mem_ms, 1),
                                            }
                                        )

                            trigger = proactive.observe_tick(
                                playing=is_playing,
                                decision=probe_res.decision,
                                speech_seen=speech_seen,
                                has_history=has_dialogue,
                            )
                            if trigger is not None:
                                if trigger == "continuation":
                                    judge_system = CONTINUATION_SYSTEM
                                    build_prompt = build_continuation_judge_prompt
                                else:
                                    judge_system = INITIATIVE_SYSTEM
                                    build_prompt = build_initiative_judge_prompt

                                def _judge_proactive() -> float | None:
                                    session = runtime.session
                                    assert session is not None
                                    turns = session.recent_dialogue_turns(runtime.proactive_cfg.max_history_turns)
                                    prompt = build_prompt(turns)
                                    if prompt is None:
                                        return None
                                    return session.score_binary_judge(judge_system, prompt)

                                prob, judge_recovered = await asyncio.to_thread(
                                    runtime.run_recovering, "proactive.judge", _judge_proactive
                                )
                                if judge_recovered:
                                    await _recovered("proactive.judge")
                                    break
                                threshold = (
                                    runtime.proactive_cfg.continuation_threshold
                                    if trigger == "continuation"
                                    else runtime.proactive_cfg.initiative_threshold
                                )
                                accepted = prob is not None and prob >= threshold
                                if recorder:
                                    _log(
                                        "proactive.judge",
                                        kind=trigger,
                                        prob=round(prob, 4) if prob is not None else None,
                                        threshold=threshold,
                                        accepted=accepted,
                                    )
                                if accepted:
                                    proactive.on_proactive_fired(trigger)
                                    await _proactive_reply(trigger)
        except WebSocketDisconnect as exc:
            close_info = {"code": exc.code, "reason": exc.reason}
        finally:
            if recv_task is not None:
                recv_task.cancel()
            for t in list(active_asr_tasks):
                t.cancel()
            if recorder:
                # Audio set aside during a generation that the disconnect ended.
                for m in deferred:
                    if m.get("bytes"):
                        _record_mic(_decode_input_pcm(m["bytes"]))
                _log("ws.close", **close_info)
                recorder.end_connection(conn)

    return app


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run clean-room tofu-duplex server (:8083)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--mmproj", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8083)
    p.add_argument("--n-ctx", type=int, default=8192)
    p.add_argument("--no-require-patched", dest="require_patched", action="store_false", default=True)
    p.add_argument("--probe-dir", type=Path, default=None, help="Option C probe bundle (stock GGUF).")
    p.add_argument("--onset-confirm", type=int, default=None, help="Ticks to confirm speech onset.")
    p.add_argument("--speak-confirm", type=int, default=None, help="Ticks to confirm ACT_SPEAK.")
    p.add_argument("--yield-confirm", type=int, default=None, help="Ticks to confirm ACT_YIELD.")
    p.add_argument("--listening-bias", type=parse_bias, default=None, help='JSON, e.g. {"ACT_IDLE": 2.0}')
    p.add_argument("--playing-bias", type=parse_bias, default=None, help='JSON, e.g. {"ACT_YIELD": -0.25}')
    p.add_argument("--asr-url", default=None, help="CPU ASR server for `transcript.ready`, e.g. http://127.0.0.1:8085")
    p.add_argument("--asr-model", default=None, help="Model name sent to the ASR server.")
    p.add_argument("--tts-url", default=DEFAULT_TTS_URL, help="speech.cpp TTS server behind `/v1/tts`.")
    p.add_argument("--tts-backend", choices=("irodori", "openai", "voicevox"), default="irodori")
    p.add_argument("--tts-voice", default="tofu")
    p.add_argument("--tts-model", default="tts-1")
    p.add_argument("--tts-speaker", type=int, default=1)
    p.add_argument("--tts-steps", type=int, default=4)
    p.add_argument("--tts-first-clause-steps", type=int, default=4)
    p.add_argument("--tts-default-speed", type=float, default=1.0)
    p.add_argument("--no-tts", action="store_true", help="Run without a TTS server (same as an empty --tts-url).")
    p.add_argument("--log-dir", type=Path, default=None, help="Record events, conversation and audio here.")
    defaults = GuardConfig()
    p.add_argument("--silence-dbfs-min", type=float, default=defaults.silence_dbfs_min)
    p.add_argument("--silence-dbfs-max", type=float, default=defaults.silence_dbfs_max)
    p.add_argument("--silence-margin-db", type=float, default=defaults.silence_margin_db)
    p.add_argument("--silence-ticks", type=int, default=6, help="0 disables the silence guard (default 6 = 1.44 s).")
    p.add_argument(
        "--max-listen-seconds", type=float, default=defaults.max_listen_seconds, help="0 disables the span cap."
    )
    flag = argparse.BooleanOptionalAction
    p.add_argument(
        "--input-agc",
        action=flag,
        default=True,
        help="Noise-gated server-side input AGC for every /v1/duplex connection.",
    )
    p.add_argument("--trim-tts-silence", action=flag, default=True, help="Trim leading/trailing dead air from TTS WAVs.")
    p.add_argument("--tts-shares-gpu", action=flag, default=True)
    p.add_argument("--substep-peek", action=flag, default=True)
    p.add_argument("--stream-reply", action=flag, default=True, help="Send a voice reply while it is written.")
    p.add_argument("--playing-silence-guard", action=flag, default=True, help="Never yield on a silent tick.")
    p.add_argument(
        "--hold-speak-on-voice",
        action=flag,
        default=False,
        help="Hold a probe ACT_SPEAK on a tick that holds sound for one tick (off by default in v0.9.4: trust the probe + continuous P0-3).",
    )
    p.add_argument("--in-gen-silence-skip", action=flag, default=True, help="No P0-3 probe on silent PCM.")
    p.add_argument(
        "--replace-history-with-asr",
        action=flag,
        default=False,
        help="Swap past user audio for its ASR text in the model's history (the screen shows it either way).",
    )
    p.add_argument(
        "--quarantine-escape",
        action=flag,
        default=True,
        help="Keep dodging replies (`えっ、何ですか`, noise, English) out of history and KV.",
    )
    p.add_argument(
        "--quarantine-repeat",
        action=flag,
        default=None,
        help="Keep a reply that copies one of the last 3 replies out of history and KV (the server runs with it on).",
    )
    p.add_argument(
        "--max-audio-history-turns",
        type=int,
        default=None,
        help="Past turns kept as raw audio; older ones are dropped whole. 0 keeps all (until the context fills)."
        " The server runs with 3.",
    )
    p.add_argument(
        "--cross-turn-repeat-penalty",
        action=flag,
        default=None,
        help="Count the text before the reply (the previous reply) in the repetition penalty window (on).",
    )
    p.add_argument("--presence-penalty", type=float, default=None, help="Presence penalty of the reply sampler.")
    p.add_argument(
        "--backchannel", action=flag, default=True, help="Send automatic backchannel events while listening."
    )
    p.add_argument(
        "--backchannel-phrases",
        default=None,
        help="Comma-separated backchannel phrases; empty uses the default set.",
    )
    p.add_argument(
        "--backchannel-wav-dir", type=Path, default=None, help="Directory of pre-recorded backchannel WAV files."
    )
    p.add_argument(
        "--backchannel-mode",
        choices=("dynamic", "static"),
        default="dynamic",
        help="Generate context-aware backchannels from live audio KV (dynamic) or cycle fixed phrases (static).",
    )
    p.add_argument("--backchannel-max-tokens", type=int, default=24)
    p.add_argument("--continuation", action=flag, default=True, help="Continue a reply cut off into silence.")
    p.add_argument("--continuation-silence", type=float, default=2.4, help="Silence seconds before judging a continuation.")
    p.add_argument("--continuation-threshold", type=float, default=0.05, help="YES probability needed for a continuation.")
    p.add_argument("--initiative", action=flag, default=True, help="Speak first after a long post-reply silence.")
    p.add_argument("--initiative-silence", type=float, default=7.0, help="Silence seconds before judging an initiative.")
    p.add_argument("--initiative-threshold", type=float, default=0.05, help="YES probability needed for an initiative.")
    p.add_argument(
        "--max-consecutive-initiatives",
        type=int,
        default=1,
        help="Max consecutive proactive initiatives without user speech (0 = unlimited).",
    )
    p.add_argument(
        "--memory-summary",
        action=flag,
        default=True,
        help="Summarize turns evicted beyond max-audio-history-turns into background text memory.",
    )
    p.add_argument(
        "--memory-summary-max-tokens",
        type=int,
        default=112,
        help="Maximum tokens generated per background memory summary update.",
    )
    return p.parse_args(argv)


# Why not the `SessionConfig` defaults: a session built without the server keeps every audio turn and
# every reply, which the long-history walks of the tests rely on. `main` serves with these instead.
SERVING_SESSION_DEFAULTS: dict[str, Any] = {"max_audio_history_turns": 3, "quarantine_repeat_replies": True}


def build_session_config(
    args: argparse.Namespace, probe: OptionCProbe | None = None, serving: bool = False
) -> SessionConfig:
    """Defaults (the serving ones when `serving`), then the probe bundle's calibration, then explicit CLI values."""
    cfg = SessionConfig(**probe.session_config_overrides()) if probe else SessionConfig()
    if serving:
        cfg = replace(cfg, **SERVING_SESSION_DEFAULTS)
    cli = {
        "speech_onset_confirm_ticks": args.onset_confirm,
        "speak_confirm_ticks": args.speak_confirm,
        "yield_confirm_ticks": args.yield_confirm,
        "listening_bias": args.listening_bias,
        "playing_bias": args.playing_bias,
        "quarantine_escape_replies": args.quarantine_escape,
        "quarantine_repeat_replies": args.quarantine_repeat,
        "cross_turn_repeat_penalty": args.cross_turn_repeat_penalty,
        "presence_penalty": args.presence_penalty,
        }
    kept = {k: v for k, v in cli.items() if v is not None}
    if args.max_audio_history_turns is not None:
        kept["max_audio_history_turns"] = args.max_audio_history_turns if args.max_audio_history_turns > 0 else None
    return replace(cfg, **kept)


def build_proactive_config(args: argparse.Namespace) -> ProactiveConfig:
    """Convert seconds-based CLI arguments to 240 ms controller ticks."""
    return ProactiveConfig(
        continuation_enabled=args.continuation,
        continuation_silence_ticks=max(1, round(args.continuation_silence / 0.24)),
        continuation_threshold=args.continuation_threshold,
        initiative_enabled=args.initiative,
        initiative_silence_ticks=max(1, round(args.initiative_silence / 0.24)),
        initiative_threshold=args.initiative_threshold,
        max_consecutive_initiatives=args.max_consecutive_initiatives,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import uvicorn

    from .llama_engine import EngineConfig, Gemma4AudioEngine

    args = parse_args(argv)
    probe = OptionCProbe(args.probe_dir) if args.probe_dir else None
    cfg = EngineConfig(
        model_path=str(args.model),
        mmproj_path=str(args.mmproj),
        n_ctx=args.n_ctx,
        kv_q8_0=True,
        swa_full=True,
        require_patched_tokens=args.require_patched,
        verify_control_tokens=probe is None,
    )
    backchannel_phrases = DEFAULT_BACKCHANNEL_PHRASES
    if args.backchannel_phrases:
        parsed_phrases = tuple(p.strip() for p in args.backchannel_phrases.split(",") if p.strip())
        if parsed_phrases:
            backchannel_phrases = parsed_phrases
    proactive_cfg = build_proactive_config(args)
    app = create_app(
        lambda: Gemma4AudioEngine(cfg),
        asr_fn=make_http_asr(args.asr_url, args.asr_model) if args.asr_url else None,
        session_cfg=build_session_config(args, probe, serving=True),
        probe=probe,
        guard_cfg=GuardConfig(
            silence_dbfs_min=args.silence_dbfs_min,
            silence_dbfs_max=args.silence_dbfs_max,
            silence_margin_db=args.silence_margin_db,
            silence_ticks=args.silence_ticks,
            max_listen_seconds=args.max_listen_seconds,
            playing_silence_guard=args.playing_silence_guard,
            in_gen_silence_skip=args.in_gen_silence_skip,
            hold_speak_on_voice=args.hold_speak_on_voice,
        ),
        stream_reply=args.stream_reply,
        tts_url=None if args.no_tts else args.tts_url,
        log_dir=args.log_dir,
        replace_history_with_asr=args.replace_history_with_asr,
        backchannel_enabled=args.backchannel,
        backchannel_phrases=backchannel_phrases,
        backchannel_wav_dir=args.backchannel_wav_dir,
        backchannel_mode=args.backchannel_mode,
        backchannel_max_tokens=args.backchannel_max_tokens,
        proactive_cfg=proactive_cfg,
        trim_tts_silence=args.trim_tts_silence,
        input_agc=args.input_agc,
        memory_summary_enabled=args.memory_summary,
        memory_summary_max_tokens=args.memory_summary_max_tokens,
        substep_peek=args.substep_peek,
        tts_backend_kind=args.tts_backend,
        tts_voice=args.tts_voice,
        tts_model=args.tts_model,
        tts_speaker=args.tts_speaker,
        tts_steps=args.tts_steps,
        tts_first_clause_steps=args.tts_first_clause_steps,
        tts_shares_gpu=args.tts_shares_gpu,
        tts_default_speed=args.tts_default_speed,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
