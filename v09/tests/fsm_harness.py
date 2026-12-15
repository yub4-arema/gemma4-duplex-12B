"""Strict KV engine fake and independent reference model for `DuplexSession` model checking.

The fake keeps one entry per KV position and remembers *which* audio frame sits there, so a test
can tell apart a real audio embedding, a literal `AUDIO_PAD_ID` text token, and audio that belongs
to another turn. The reference model is written from `v09/docs/01` and never reads session state.

Onset rule, listening and playback alike: speech latches only after `onset` consecutive non-idle
ticks (or a confirmed YIELD). A shorter run expires on the first IDLE. A run still in progress when
playback stops continues into listening.

Playback boundary: PCM is carried into the listening span only if the client stopped because of a YIELD,
or if a non-idle run is still in progress at the stop. The span starts latched only for a YIELD or for a
run that already passed the onset rule. An IDLE tick during playback ends the run and also forgets that
it was confirmed: a backchannel that ended while the reply played on is neither carried nor latched, and a
single later blip cannot revive it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import hashlib
from typing import Sequence

import numpy as np

from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    BOA_ID,
    CONTROL_SLOTS,
    EOA_ID,
    TURN_END,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig

AUDIO = "aud"
TOKEN = "tok"


@dataclass
class _Cfg:
    max_audio_span_tokens: int
    n_ctx: int = 8192


class StrictKVEngine:
    """`AudioEngineLike` that rejects non-monotonic KV use instead of tolerating it."""

    def __init__(self, max_audio_span_tokens: int = 500, n_ctx: int = 8192) -> None:
        self.cfg = _Cfg(max_audio_span_tokens, n_ctx)
        self.vocab_size = 2048
        self._pieces: dict[int, str] = {**CONTROL_SLOTS, TURN_END: "<turn|>"}
        self._ids: dict[str, int] = {v: k for k, v in self._pieces.items()}
        self._next_id = 300
        self.slots: list[tuple[str, object]] = []
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._tail = np.zeros(0, dtype=np.float32)
        self._logits: np.ndarray | None = None
        self.decisions: deque[int] = deque()
        self.generation: deque[int] = deque()
        self.push_log: list[bytes] = []
        self.violations: list[str] = []
        self.literal_pad_decodes = 0

    # -- tokenizer ---------------------------------------------------------
    def _intern(self, piece: str) -> int:
        if piece not in self._ids:
            self._ids[piece] = self._next_id
            self._pieces[self._next_id] = piece
            self._next_id += 1
            assert self._next_id < self.vocab_size, "fake vocabulary exhausted"
        return self._ids[piece]

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        if text in ("system\n", "user\n", "model\n", "thought\n", "\n"):
            return [self._intern(text)]
        return [self._intern(f"c:{ch}") for ch in text]

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        piece = self._pieces.get(int(token_id), "")
        return piece[2:] if piece.startswith("c:") else (piece if special else "")

    def is_eog(self, token_id: int) -> bool:
        return int(token_id) == TURN_END

    # -- KV ----------------------------------------------------------------
    def _append(self, kind: str, value: object) -> None:
        if self.cur_pos != len(self.slots):
            self.violations.append(f"non-monotonic append: cur_pos={self.cur_pos} len={len(self.slots)}")
        self.slots.append((kind, value))
        self.cur_pos += 1

    def reset(self) -> None:
        self.slots.clear()
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._tail = np.zeros(0, dtype=np.float32)
        self._logits = None

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        if not 0 <= pos <= self.cur_pos:
            raise ValueError(f"invalid rollback pos={pos} cur_pos={self.cur_pos}")
        del self.slots[pos:]
        self.cur_pos = pos
        self._logits = None

    def _set_logits(self, preferred: int) -> None:
        self._logits = np.full(self.vocab_size, -50.0, dtype=np.float32)
        self._logits[preferred] = 50.0

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        if tokens and self.in_audio_span:
            self.violations.append("text tokens decoded inside an open audio span")
        for t in tokens:
            if int(t) == AUDIO_PAD_ID:
                self.literal_pad_decodes += 1
            self._append(TOKEN, int(t))
        self._logits = None
        if tokens and compute_last_logits:
            self._set_logits(self.generation.popleft() if self.generation else TURN_END)
        return len(tokens)

    def get_last_logits(self) -> np.ndarray:
        if self._logits is None:
            raise RuntimeError("no active logits (rolled back or not requested)")
        return self._logits.copy()

    def open_audio_span(self, prefix_ids: Sequence[int]) -> int:
        if self.in_audio_span:
            raise RuntimeError("audio span is already open")
        assert int(prefix_ids[-1]) == BOA_ID
        n = self.decode_tokens(prefix_ids)
        self.in_audio_span = True
        self.audio_span_tokens = 0
        self._tail = np.zeros(0, dtype=np.float32)
        return n

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int:
        if not self.in_audio_span:
            raise RuntimeError("audio span is not open")
        buf = np.concatenate([self._tail, np.asarray(pcm_f32, dtype=np.float32).reshape(-1)])
        if flush_pad and buf.size % AUDIO_FRAME_SAMPLES:
            pad = AUDIO_FRAME_SAMPLES - buf.size % AUDIO_FRAME_SAMPLES
            buf = np.concatenate([buf, np.zeros(pad, dtype=np.float32)])
        n = buf.size // AUDIO_FRAME_SAMPLES
        self._tail = buf[n * AUDIO_FRAME_SAMPLES :].copy()
        for i in range(n):
            if self.audio_span_tokens >= self.cfg.max_audio_span_tokens:
                self._append(TOKEN, EOA_ID)
                self._append(TOKEN, BOA_ID)
                self.audio_span_tokens = 0
            frame = buf[i * AUDIO_FRAME_SAMPLES : (i + 1) * AUDIO_FRAME_SAMPLES]
            sig = hashlib.blake2b(frame.tobytes(), digest_size=8).digest()
            self.push_log.append(sig)
            self._append(AUDIO, sig)
            self.audio_span_tokens += 1
        self._logits = None
        return n

    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int:
        if not self.in_audio_span:
            raise RuntimeError("audio span is not open")
        self.push_audio_pcm(np.zeros(0, dtype=np.float32), flush_pad=True)
        self.in_audio_span = False
        n = self.decode_tokens(tail_ids)
        if compute_last_logits:
            self._set_logits(self.decisions.popleft())
        return n

    # -- observation -------------------------------------------------------
    def expected_trace(self) -> list[int]:
        """What `DuplexSession.trace_tokens()` must return if its mirror matches the KV."""
        return [AUDIO_PAD_ID if kind == AUDIO else int(value) for kind, value in self.slots]  # type: ignore[arg-type]

    def audio_blocks(self) -> list[list[bytes]]:
        """Group audio slots per `<|audio> ... <audio|>` turn, merging 20 s splits."""
        blocks: list[list[bytes]] = []
        current: list[bytes] | None = None
        in_part = 0
        i = 0
        while i < len(self.slots):
            kind, value = self.slots[i]
            if kind == AUDIO:
                if current is None:
                    self.violations.append(f"audio slot outside an audio turn at pos {i}")
                    current = []
                    blocks.append(current)
                current.append(value)  # type: ignore[arg-type]
                in_part += 1
                if in_part > self.cfg.max_audio_span_tokens:
                    self.violations.append(f"audio part longer than max span at pos {i}")
            elif value == BOA_ID:
                current = []
                blocks.append(current)
                in_part = 0
            elif value == EOA_ID:
                if i + 1 < len(self.slots) and self.slots[i + 1] == (TOKEN, BOA_ID):
                    if in_part != self.cfg.max_audio_span_tokens:
                        self.violations.append(f"split before the max span at pos {i}")
                    i += 2
                    in_part = 0
                    continue
                current = None
            i += 1
        return blocks


def pcm_tick(counter: int, n_frames: int = 1) -> np.ndarray:
    """Audible PCM whose content is unique per tick, so every KV audio slot is traceable."""
    t = np.arange(n_frames * AUDIO_FRAME_SAMPLES, dtype=np.float32) / 16000.0
    return (0.05 * np.sin(2.0 * np.pi * (200.0 + 7.0 * counter) * t)).astype(np.float32)


@dataclass(frozen=True)
class Params:
    onset: int = 1
    speak: int = 1
    yield_: int = 1
    fallback: int = 3
    lookback: int = 3
    preroll: int = 2
    max_span: int = 5
    frames_per_tick: int = 2

    def session_config(self) -> SessionConfig:
        return SessionConfig(
            speech_onset_confirm_ticks=self.onset,
            speak_confirm_ticks=self.speak,
            yield_confirm_ticks=self.yield_,
            post_speech_idle_fallback_ticks=self.fallback,
            idle_lookback_frames=self.lookback,
            playing_carryover_preroll_frames=self.preroll,
            temperature=0.0,
        )


@dataclass(frozen=True)
class Ref:
    """Reference FSM state; counters saturate where behaviour no longer depends on them."""

    mode: str = "listen"  # listen | spoken | play | yielded
    latched: bool = False
    post_idle: int = 0
    onset_run: int = 0
    speak_run: int = 0
    yield_run: int = 0
    followup: bool = False
    heard_playing: bool = False
    asr_done: bool = True
    play_run: int = 0
    confirmed: bool = False  # speech heard during playback passed the onset rule

    def tick(self, act: int, p: Params) -> tuple["Ref", int, bool, bool]:
        """Return `(next_state, returned_decision, dropped_idle, fallback_speak)`."""
        if self.mode in ("play", "yielded"):
            # After a YIELD the session keeps listening until the client confirms the stop.
            if act == ACT_IDLE:
                # The run is over, and so is the confirmation that came with it.
                return replace(self, yield_run=0, play_run=0, confirmed=False), ACT_IDLE, False, False
            run = min(self.play_run + 1, p.onset)
            s = replace(self, heard_playing=True, play_run=run, confirmed=self.confirmed or run >= p.onset)
            if act == ACT_LISTEN:
                return replace(s, yield_run=0), ACT_LISTEN, False, False
            streak = self.yield_run + 1
            if streak < p.yield_:
                return replace(s, yield_run=streak), ACT_LISTEN, False, False
            return replace(s, mode="yielded", yield_run=0, confirmed=True), ACT_YIELD, False, False

        s = replace(self, followup=False)
        if act == ACT_LISTEN:
            run = min(self.onset_run + 1, p.onset)
            return replace(s, onset_run=run, speak_run=0, post_idle=0, latched=s.latched or run >= p.onset), ACT_LISTEN, False, False
        if act == ACT_IDLE:
            s = replace(s, onset_run=0, speak_run=0)
            if not s.latched:
                return s, ACT_IDLE, True, False
            idle = s.post_idle + 1
            if idle >= p.fallback:
                return replace(s, mode="spoken", post_idle=0), ACT_SPEAK, False, True
            return replace(s, post_idle=idle), ACT_LISTEN, False, False
        run = s.speak_run + 1
        if run < p.speak:
            return replace(s, onset_run=0, speak_run=run, post_idle=0), ACT_LISTEN, False, False
        return replace(s, mode="spoken", onset_run=0, speak_run=0, post_idle=0), ACT_SPEAK, False, False


@dataclass
class _Turn:
    audio: list[bytes]
    replaced: bool = False


_TICKS = {"L": ACT_LISTEN, "I": ACT_IDLE, "S": ACT_SPEAK, "Y": ACT_YIELD}


@dataclass
class Harness:
    """Drive a real `DuplexSession` and check every invariant against the reference model."""

    p: Params
    ref: Ref = field(default_factory=Ref)

    def __post_init__(self) -> None:
        self.engine = StrictKVEngine(max_audio_span_tokens=self.p.max_span)
        self.session = DuplexSession(
            self.engine,
            system_text="固定",
            history=[HistoryTurn(user_text="や", ai_text="よ")],
            cfg=self.p.session_config(),
        )
        self.session.start()
        self.turns: list[_Turn] = []
        self.span: list[bytes] = []
        self.playing: list[bytes] = []
        self.onset: int | None = None
        self.reply = ""
        self.counter = 0

    def actions(self) -> list[str]:
        r = self.ref
        if r.mode == "spoken":
            return ["reply", "text"]
        if r.mode == "yielded":
            acts = ["L", "I", "Y", "stop_yield", "stop_yield_trunc"]
        elif r.mode == "play":
            acts = ["L", "I", "Y", "stop", "stop_trunc"]
        else:
            acts = ["L", "S"] if r.followup else ["L", "I", "S"]
            acts += ["dup_stop", "dup_stop_yield"]
        acts.append("text")
        return acts if r.asr_done else acts + ["asr"]

    def apply(self, action: str, check: bool = True) -> None:
        if action in _TICKS:
            self._tick(_TICKS[action])
        elif action == "reply":
            self._reply()
        elif action == "text":
            # A `/v1/judge` turn borrows the KV; `check` then requires the live stream to be back.
            was_open = self.engine.in_audio_span
            self.session.generate_text_turn("コメ")
            # A YIELD awaiting its stop leaves the probe tail seated; the rebuild reopens the span.
            assert self.engine.in_audio_span is (was_open or self.ref.mode == "yielded")
        elif action.startswith("dup_stop"):
            before = list(self.engine.slots)
            pushed = self.session.transition_playing_to_listening(
                spoken_prefix="x", triggered_by_yield=action.endswith("yield")
            )
            assert pushed == 0 and self.engine.slots == before
        elif action == "asr":
            assert self.session.replace_last_user_audio_with_asr("も") is True
            self.turns[-1].replaced = True
            self.ref = replace(self.ref, asr_done=True)
        else:
            self._stop(by_yield="yield" in action, truncate=action.endswith("trunc"))
        if check:
            self.check()

    def _tick(self, act: int) -> None:
        nxt, want_dec, want_drop, want_fallback = self.ref.tick(act, self.p)
        engine = self.engine
        before = list(engine.slots)
        if not engine.in_audio_span:  # resuming after a YIELD: the probe tail is rewound first
            before = before[: -len(self.session.prompt.build_probe_tail_ids())]
        pushed_from = len(engine.push_log)
        engine.decisions.append(act)
        self.counter += 1
        res = self.session.step_audio(pcm_tick(self.counter, self.p.frames_per_tick))
        assert res is not None
        new = engine.push_log[pushed_from : pushed_from + self.p.frames_per_tick]
        assert len(new) == self.p.frames_per_tick

        assert (res.decision, res.dropped_idle, res.fallback_speak) == (want_dec, want_drop, want_fallback), (
            f"FSM diverged for act={act} state={self.ref}"
        )
        assert res.raw_decision == act

        if self.ref.mode in ("play", "yielded"):
            pre = len(self.playing)
            self.playing += new
            if act in (ACT_LISTEN, ACT_YIELD) and self.onset is None:
                self.onset = pre
        self.span += new
        if want_drop:
            self.span = self.span[-self.p.lookback :]
        closed = nxt.mode == "spoken" or want_dec == ACT_YIELD
        assert engine.in_audio_span is (not closed)
        if not closed:
            parts = self.p.max_span
            assert engine.audio_span_tokens == (len(self.span) - 1) % parts + 1
            if not want_drop:
                # Exact rollback: the probe tail vanishes and only the new audio remains.
                assert engine.slots[: len(before)] == before
                added = engine.slots[len(before) :]
                assert [v for k, v in added if k == AUDIO] == new
                assert all(v in (EOA_ID, BOA_ID) for k, v in added if k == TOKEN)
        self.ref = nxt

    def _reply(self) -> None:
        engine = self.engine
        engine.generation.extend([engine.tokenize("お")[0], engine.tokenize("は")[0], TURN_END])
        self.reply = self.session.generate_reply().text
        assert self.reply == "おは"
        self.session.enter_playing(user_turn_text=None, user_audio_n_tokens=len(self.span), ai_text=self.reply)
        self.turns.append(_Turn(list(self.span)))
        self.span, self.playing, self.onset = [], [], None
        self.ref = Ref(mode="play", asr_done=False)

    def _stop(self, by_yield: bool, truncate: bool) -> None:
        carry: list[bytes] = []
        if by_yield or self.ref.play_run > 0:
            start = max(0, (self.onset or 0) - self.p.preroll)
            carry = self.playing[start:]
        pushed = self.session.transition_playing_to_listening(
            spoken_prefix="お" if truncate else self.reply, triggered_by_yield=by_yield
        )
        assert pushed == len(carry)
        self.span, self.playing, self.onset = list(carry), [], None
        self.ref = Ref(
            latched=by_yield or (self.ref.confirmed and self.ref.play_run > 0),
            onset_run=self.ref.play_run,
            followup=by_yield,
            asr_done=self.ref.asr_done,
        )

    def check(self) -> None:
        engine = self.engine
        assert engine.violations == []
        assert engine.literal_pad_decodes == 0, "AUDIO_PAD_ID was decoded as a literal text token"
        assert engine.cur_pos == len(engine.slots)
        assert self.session.trace_tokens() == engine.expected_trace(), "session KV mirror diverged"
        blocks = engine.audio_blocks()
        assert engine.violations == []
        assert blocks and blocks[-1] == self.span, "live audio span content differs from what was heard"
        remaining = blocks[:-1]
        for turn in self.turns:
            if remaining and remaining[0] == turn.audio:
                remaining = remaining[1:]
            else:
                # Only a turn already replaced by ASR text may lose its audio.
                assert turn.replaced, "history audio embeddings were lost or swapped"
        assert remaining == [], "KV holds audio that belongs to no history turn"
