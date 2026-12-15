"""Full-duplex conversation state machine (`v09`) enforcing P0-1..P0-5, LCP reuse, and carryover."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import difflib
import itertools
import re
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from . import audio_dsp as dsp
from .probe import LISTENING, PLAYING, OptionCProbe
from .protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    ALLOWED_DECISION_IDS,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    BOA_ID,
    EOA_ID,
    EOI_ID,
    EVT_LISTENING,
    EVT_PLAYING,
    IMAGE_BOI_ID,
    IMAGE_PAD_ID,
    MAX_AUDIO_SPAN_TOKENS,
    PLAYING_ALLOWED,
    STEP_FRAMES,
    TURN_END,
    USER_TURN_ALLOWED,
    YIELD_FOLLOWUP_ALLOWED,
    HistoryTurn,
    PromptBuilder,
    apply_repetition_penalty,
    build_forbidden_gen_ids,
    find_image_spans,
    has_sentence_repetition_loop,
    has_token_ngram_loop,
    pick_decision,
    sample_next_token,
)


class AudioEngineLike(Protocol):
    """Minimal engine interface satisfied by both `Gemma4AudioEngine` and test fakes."""

    cur_pos: int
    vocab_size: int
    in_audio_span: bool
    audio_span_tokens: int
    cfg: Any

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]: ...
    def token_to_piece(self, token_id: int, special: bool = False) -> str: ...
    def is_eog(self, token_id: int) -> bool: ...
    def reset(self) -> None: ...
    def checkpoint(self) -> int: ...
    def rollback(self, pos: int) -> None: ...
    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int: ...
    def get_last_logits(self) -> np.ndarray: ...
    def open_audio_span(self, prefix_ids: Sequence[int]) -> int: ...
    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int: ...
    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int: ...


@dataclass
class SessionConfig:
    """Runtime hyperparameters for full-duplex turn management and sampling."""

    max_voice_tokens: int = 128
    step_frames: int = STEP_FRAMES
    idle_lookback_frames: int = 12  # 480 ms
    post_speech_idle_fallback_ticks: int = 10  # 2.4 s
    playing_carryover_preroll_frames: int = 12  # 480 ms
    temperature: float = 0.7
    top_p: float = 0.9
    repeat_penalty: float = 1.15
    repeat_last_n: int = 64
    presence_penalty: float = 0.0
    # Why on by default: the stock `llama-server` also puts the prompt's text tokens (audio ones excluded)
    # into the repetition window, so the previous reply is penalised; without it 12 identical replies in a
    # row were measured, and the first token of a reply never saw any penalty.
    cross_turn_repeat_penalty: bool = True
    # Why a cap: with every past turn kept as raw audio the model copies its own earlier replies
    # (loops on 318 measured runs fell to 0 with 3). Turns beyond it are dropped whole, not turned into
    # ASR text, because text history next to audio history made it answer from the text.
    # Why `None` here and 3 on the command line: the walks over long histories in the tests assume that
    # every audio turn stays in the KV; `server.build_session_config` sets the value the server runs with.
    max_audio_history_turns: int | None = None
    # Why a reply that repeats a recent one stays out of history: the penalty lowers the copy rate but
    # cannot rule it out, and a kept copy seeds the next one. Off here for the same reason as the cap
    # (the fake engines of the tests answer the same text every turn); the command line turns it on.
    quarantine_repeat_replies: bool = False
    decision_bias: dict[int, float] = field(default_factory=dict)
    # Per-state calibration; `None` falls back to `decision_bias`.
    listening_bias: dict[int, float] | None = None
    playing_bias: dict[int, float] | None = None
    # Causal EMA of the decision scores over the ticks of one span (1.0 = off).
    logit_ema_alpha_listening: float = 1.0
    logit_ema_alpha_playing: float = 1.0
    ctx_soft_limit: int = 6400
    # Why trim down to a lower mark: every trim re-decodes the whole remaining history, audio included.
    # Dropping one turn per turn at the limit repeated that cost on every following turn.
    ctx_trim_target: int = 4800
    # Why on by default: a reply that dodges the question (`えっ、何ですか`) kept in history teaches the next
    # reply to dodge too; 14 turns in a row were measured without this.
    quarantine_escape_replies: bool = True
    # Why a cap: one image takes about 400 KV positions, and every later trim or rebuild decodes it again.
    # The one on display always stays; older ones leave first.
    max_images: int = 2
    in_gen_probe_token_interval: int = 8
    speech_onset_confirm_ticks: int = 1
    speak_confirm_ticks: int = 1
    yield_confirm_ticks: int = 1


@dataclass
class ProbeResult:
    """Outcome of probing incoming PCM frames at a 240 ms step boundary."""

    decision: int
    raw_decision: int
    logits_summary: dict[int, float]
    dropped_idle: bool = False
    fallback_speak: bool = False
    audio_tokens_in_turn: int = 0
    # The probe said LISTEN but nothing was heard before it: the span was rewound as an idle one.
    muted: bool = False
    # The probe said SPEAK on a voiced tick: held back as LISTEN for one tick.
    speak_held: bool = False


@dataclass
class GenerateResult:
    """Outcome of generating an AI reply after `ACT_SPEAK` or a text turn."""

    text: str
    token_ids: list[int]
    interrupted: bool = False
    carryover_pcm: np.ndarray | None = None
    stopped_reason: str = "eog"


@dataclass
class _CachedAudio:
    """Raw frames of one history turn, kept until ASR text replaces it."""

    # Why not key on `id(turn)` alone: the strong reference keeps that id from being recycled.
    turn: HistoryTurn
    audio_id: int
    frames: list[np.ndarray]
    # Why keep it: audio-only history has no text, and a rebuilt session drops audio to stay small.
    asr_text: str | None = None


@dataclass(eq=False)
class ShownImage:
    """One image on display: its encoding plus the unique KV items that stand for its positions.

    Why `uid` and not the pixel digest: the same picture shown twice is two pushes, and a history turn
    may only claim KV rows that this very push wrote.
    """

    uid: int
    enc: Any
    kv_items: tuple[tuple[str, int, int, int], ...]


@dataclass
class _LiveState:
    """What a text turn has to put back after borrowing the KV cache."""

    playing: bool
    pending_reply: bool
    frames: list[np.ndarray]
    heard: bool
    onset_idx: int | None
    speech_run: int
    speech_confirmed: bool
    yield_streak: int
    # Listening side: an image shown mid-utterance rebuilds the span, and none of this may reset.
    speech_seen: bool = False
    post_speech_idle: int = 0
    listen_onset_streak: int = 0
    speak_streak: int = 0
    speak_held: bool = False
    yield_followup_pending: bool = False


_CLAUSE_PUNCT_RE = re.compile(r"[、。！？!?]$")

# Why phrases and not bare words: a user may really talk about English or noise-cancelling headphones.
_ESCAPE_STRONG_RE = re.compile(
    "言語スイッチ|通信状態|奇妙な音|音声ファイル|聞き取(?:れ|り(?:にく|づら|ま))"
    "|ノイズ(?:だけ|ばかり|しか|のよう|みたい|が(?:多|入|混|ひど|大き)|ですか|でした|です)"
    "|英語(?:のよう|っぽ|に聞こえ|に切り替|が流れ|が混|を話し|で話してい)"
    "|何を言(?:っ|われ)|何と言(?:っ|われ)"
    "|雑音(?:だけ|ばかり|しか)|(?:音声|音|声)が(?:途切れ|途絶え|乱れ)"
    "|今の(?:音声|音|声)は(?:何|なに)"
)
_ESCAPE_ASKBACK_RE = re.compile(r"^(?:えっ|え|あれ|ん)[、，,…\s]*(?:何|なに)(?:ですか|でしょう|って|を言)")
_ESCAPE_SIGNAL_WORDS = ("英語", "ノイズ", "雑音", "音声", "聞こえ", "通話", "受信", "通信")


def is_escape_reply(text: str) -> bool:
    """Whether a reply is a stock dodge (`えっ、何ですか`, noise, English, signal talk) instead of an answer."""
    t = "".join(text.split())
    if not t:
        return False
    if _ESCAPE_STRONG_RE.search(t):
        return True
    # Why not two signal words on their own: `はい、音声はちゃんと聞こえてますよ` is an answer, and taking it
    # for a dodge also erased the question it answered.
    return bool(_ESCAPE_ASKBACK_RE.match(t)) and (len(t) <= 40 or any(w in t for w in _ESCAPE_SIGNAL_WORDS))


_REPEAT_IGNORED_CHARS_RE = re.compile(r"[\s、。，．,.!?！？…・「」『』（）()\[\]~〜ー-]+")
_REPEAT_MIN_CHARS = 5
_REPEAT_LOOKBACK_TURNS = 3


def _normalize_reply(text: str) -> str:
    return _REPEAT_IGNORED_CHARS_RE.sub("", text)


def is_repeat_reply(ai_text: str, recent_ai_texts: Sequence[str], threshold: float = 0.9) -> bool:
    """Whether a reply copies one of the last turns' replies (equal, or at least `threshold` similar).

    Spaces and punctuation are ignored. Replies of 4 characters or fewer never count: `はい。` twice in
    a row is a normal back-channel, not a loop.
    """
    cur = _normalize_reply(ai_text)
    if len(cur) < _REPEAT_MIN_CHARS:
        return False
    for prev_text in list(recent_ai_texts)[-_REPEAT_LOOKBACK_TURNS:]:
        prev = _normalize_reply(prev_text)
        if len(prev) < _REPEAT_MIN_CHARS:
            continue
        if cur == prev or difflib.SequenceMatcher(None, cur, prev, autojunk=False).ratio() >= threshold:
            return True
    return False


def _scores_are_finite(logits: np.ndarray, allowed: Sequence[int]) -> bool:
    return all(np.isfinite(float(logits[int(tid)])) for tid in allowed)


def _extract_logits_summary(logits: np.ndarray, allowed: Sequence[int]) -> dict[int, float]:
    # Why not report NaN/Inf: the server would serialize them into invalid JSON.
    return {int(tid): round(float(logits[int(tid)]), 4) for tid in allowed if np.isfinite(float(logits[int(tid)]))}


def _candidate_ids(logits: np.ndarray, k: int = 4096) -> np.ndarray | None:
    """Ids of the `k` largest logits in id order, or `None` when the vocabulary is no larger than `k`."""
    if logits.shape[0] <= k:
        return None
    return np.sort(np.argpartition(logits, -k)[-k:])


def _sample_reply_token(
    logits: np.ndarray,
    forbidden_ids: np.ndarray,
    recent_token_ids: Sequence[int],
    temperature: float,
    top_p: float,
    repeat_penalty: float,
    repeat_last_n: int,
    rng: np.random.Generator | None = None,
    presence_penalty: float = 0.0,
) -> int:
    """`sample_next_token`, sorting only the likeliest candidates when they hold the whole nucleus.

    Why not the whole vocabulary every time: sorting 262k probabilities cost about 28 ms per token,
    more than half of the time the first spoken sentence waited for.
    """
    work = apply_repetition_penalty(
        logits,
        recent_token_ids=recent_token_ids,
        repeat_penalty=repeat_penalty,
        repeat_last_n=repeat_last_n,
        presence_penalty=presence_penalty,
    )
    ids = _candidate_ids(work)
    # Why only inside (0, 1): `sample_next_token` applies no cut-off at 0 or at 1 and above.
    if ids is not None and temperature > 0.0 and 0.0 < top_p < 1.0:
        forbidden = np.asarray(forbidden_ids, dtype=np.int64)
        forbidden = forbidden[(forbidden >= 0) & (forbidden < work.shape[0])]
        # Why not take the cut when ids tie across it: `argpartition` keeps an arbitrary subset of the
        # tied logits, so the nucleus could differ from the full sort's.
        outside = np.ones(work.shape[0], dtype=bool)
        outside[ids] = False
        tie_at_cut = bool(outside.any()) and float(work[outside].max()) >= float(work[ids].min())
        if not tie_at_cut:
            probs = np.exp((work - np.max(work)) / temperature, dtype=np.float32)
            probs[forbidden] = 0.0
            held = float(probs[ids].sum(dtype=np.float64))
            # The cut-off is a share of the whole distribution, so restate it as a share of the candidates.
            local_top_p = top_p * float(probs.sum(dtype=np.float64)) / held if held > 0.0 else 1.0
            if local_top_p < 1.0:
                local = np.flatnonzero(np.isin(ids, forbidden))
                picked = sample_next_token(
                    work[ids], forbidden_ids=local, temperature=temperature, top_p=local_top_p, rng=rng
                )
                return int(ids[picked])
    return sample_next_token(work, forbidden_ids=forbidden_ids, temperature=temperature, top_p=top_p, rng=rng)


def _to_floor_frames(
    pcm_chunk: np.ndarray,
    pending_tail: np.ndarray,
    rng: np.random.Generator,
    playing: bool,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Remove digital zeros (P0-5) and slice into exact 40 ms (640-sample) frames.

    `playing` audio gets the comfort floor; listening audio only has its exact zeros replaced.
    """
    arr = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return [], pending_tail
    if playing:
        protected = dsp.ensure_comfort_floor(arr, rng)
    else:
        # Why not the floor here too: even added to silent frames only, it broke transcription of real
        # microphone speech. Why keep it while playing: without it fewer real barge-ins yielded.
        protected = np.where(arr == 0.0, np.float32(1e-6), arr)
    buf = np.concatenate([pending_tail, protected]) if pending_tail.size else protected
    n_frames = buf.size // AUDIO_FRAME_SAMPLES
    frames = [buf[i * AUDIO_FRAME_SAMPLES : (i + 1) * AUDIO_FRAME_SAMPLES].copy() for i in range(n_frames)]
    rem = buf[n_frames * AUDIO_FRAME_SAMPLES :].copy()
    return frames, rem


class TextTurnFailed(RuntimeError):
    """A text turn could not be decoded; the live audio stream it interrupted is back as it was."""


class DuplexSession:
    """Manage Gemma 4 KV prefix reuse, FSM probes, P0-1..P0-5 guards, and text/voice replies.

    With `probe=None` turn decisions are control tokens read from the model's own logits.
    With an `OptionCProbe` the KV stays in stock Gemma 4 format and decisions come from the
    hidden states of the audio frames; the span then stays open until `ACT_SPEAK`.
    """

    def __init__(
        self,
        engine: AudioEngineLike,
        system_text: str = "",
        history: Sequence[HistoryTurn] | None = None,
        cfg: SessionConfig | None = None,
        seed: int = 20261213,
        probe: OptionCProbe | None = None,
    ) -> None:
        self.engine = engine
        self.probe = probe
        if probe is not None:
            if not hasattr(engine, "get_last_n_embeddings"):
                raise TypeError("Option C needs an engine that exposes `get_last_n_embeddings`")
            n_embd = getattr(engine, "n_embd_out", probe.embedding_dim)
            if n_embd != probe.embedding_dim:
                raise ValueError(f"Probe expects embedding_dim {probe.embedding_dim}, engine gives {n_embd}")
            if cfg is None:
                cfg = SessionConfig(**probe.session_config_overrides())
        self.cfg = cfg or SessionConfig()
        self.prompt = PromptBuilder(engine.tokenize, native=probe is not None)
        self.forbidden_ids = build_forbidden_gen_ids(engine.tokenize, int(engine.vocab_size))
        self._rng = np.random.default_rng(seed)

        self.system_text: str = system_text
        self._history_audio: dict[int, _CachedAudio] = {}
        self._image_uids = itertools.count(1)
        self._shown: ShownImage | None = None  # the image on display
        self._live_image: ShownImage | None = None  # the one in the open listening turn's prefix
        self.history = list(history or [])
        self.playing: bool = False
        self.committed_turn_id: int | None = None
        self.quarantined_turns: int = 0
        self._quarantined_playback: bool = False
        # Why not `history[-1]`: a history adopted during the playback ends with someone else's turn.
        self._playback_turn: HistoryTurn | None = None

        self.speech_seen_in_span: bool = False
        self.post_speech_idle_ticks: int = 0
        self.speech_seen_in_playing_span: bool = False
        self.playing_speech_onset_idx: int | None = None
        self._yield_followup_pending: bool = False
        self._listen_onset_streak: int = 0
        self._speak_streak: int = 0
        self._yield_streak: int = 0
        self._playing_speech_run: int = 0
        self._playing_speech_confirmed: bool = False
        self._yield_awaiting_stop: bool = False
        self._speak_held: bool = False

        self._turn_start: int = 0
        self._audio_pos: int = 0
        self._span_seq: int = 0
        self._current_span_id: int = 0
        self._span_audio_total: int = 0
        self._active_span_tokens: int = 0
        self._span_state: str = LISTENING
        self._span_scores: dict[int, float] | None = None  # EMA over the ticks of the live span

        self._kv_tokens: list[Any] = []
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames: list[np.ndarray] = []
        self._playing_frames: list[np.ndarray] = []

    @property
    def history(self) -> list[HistoryTurn]:
        return self._history

    @history.setter
    def history(self, turns: Sequence[HistoryTurn]) -> None:
        """Adopt a new history; audio turns whose frames this session never heard lose their audio."""
        self._history = [self._replayable(t) for t in turns]
        live = {id(t) for t in self._history}
        self._history_audio = {k: v for k, v in self._history_audio.items() if k in live}

    def _cached_audio(self, turn: HistoryTurn) -> _CachedAudio | None:
        record = self._history_audio.get(id(turn))
        return record if record is not None and record.turn is turn else None

    def _replayable(self, turn: HistoryTurn) -> HistoryTurn:
        if turn.user_image_n_tokens is not None and turn.user_image is None:
            # Why not keep the count: without the pushed rows it renders as literal `IMAGE_PAD_ID` text.
            turn = replace(turn, user_image_n_tokens=None)
            if turn.user_text is None and turn.user_audio_n_tokens is None:
                turn = replace(turn, user_text="")
        # Why not keep the frame count: without frames it renders as literal `AUDIO_PAD_ID` text.
        if turn.user_text is None and turn.user_audio_n_tokens is not None and self._cached_audio(turn) is None:
            return replace(turn, user_text="", user_audio_n_tokens=None)
        return turn

    def _commit_turn(self, turn: HistoryTurn) -> None:
        """Append a finished turn, taking over the audio of the span it was heard in."""
        self.committed_turn_id = None
        if self._live_image is not None:
            turn = replace(turn, user_image_n_tokens=self._live_image.enc.n_tokens, user_image=self._live_image)
            self._live_image = None
        if turn.user_text is None and self._listening_frames:
            frames = [f.copy() for f in self._listening_frames]
            self._history_audio[id(turn)] = _CachedAudio(turn, self._current_span_id, frames)
            self.committed_turn_id = self._current_span_id
        self.history.append(self._replayable(turn))

    def _replace_turn(self, idx: int, updated: HistoryTurn) -> None:
        old = self.history[idx]
        record = self._cached_audio(old)
        self._history_audio.pop(id(old), None)
        if record is not None and updated.user_text is None:
            self._history_audio[id(updated)] = _CachedAudio(updated, record.audio_id, record.frames, record.asr_text)
        if old is self._playback_turn:
            self._playback_turn = updated
        self.history[idx] = updated

    def listening_pcm(self) -> np.ndarray:
        """Return the audio of the current user utterance, excluding dropped and playback-time audio."""
        if not self._listening_frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._listening_frames)

    def trace_tokens(self) -> list[int]:
        """Return KV token IDs substituting `AUDIO_PAD_ID` for audio frame entries (for tests)."""
        out: list[int] = []
        for x in self._kv_tokens:
            if not isinstance(x, tuple):
                out.append(int(x))
            elif x[0] == "image":
                out.append(IMAGE_BOI_ID if x[2] == 0 else EOI_ID if x[2] == x[3] - 1 else IMAGE_PAD_ID)
            else:
                out.append(AUDIO_PAD_ID)
        return out

    def _max_audio_span(self) -> int:
        return int(getattr(self.engine.cfg, "max_audio_span_tokens", MAX_AUDIO_SPAN_TOKENS))

    def _decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        n = self.engine.decode_tokens(toks, compute_last_logits=compute_last_logits)
        self._kv_tokens.extend(toks)
        return n

    def _rollback(self, pos: int) -> None:
        self.engine.rollback(pos)
        self._kv_tokens = self._kv_tokens[:pos]
        self.engine.in_audio_span = False
        self.engine.audio_span_tokens = 0

    def _open_span(self, evt_id: int, prefix_in_kv: bool = False) -> None:
        self._span_seq += 1
        self._current_span_id = self._span_seq
        self._span_audio_total = 0
        self._active_span_tokens = 0
        self._span_state = PLAYING if evt_id == EVT_PLAYING else LISTENING
        self._span_scores = None
        if self.probe is not None:
            self.probe.reset_state()
        if prefix_in_kv:
            self.engine.in_audio_span = True
            self.engine.audio_span_tokens = 0
        else:
            self._live_image = self._shown if evt_id == EVT_LISTENING and self._shown_unplaced() else None
            if self._live_image is None:
                open_ids = self.prompt.build_audio_turn_open_ids(evt_id)
                self.engine.open_audio_span(open_ids)
                self._kv_tokens.extend(open_ids)
            else:
                # Why the image before the audio: measured, audio after an image is heard as well as alone.
                self._decode_tokens(self.prompt.build_image_turn_open_ids())
                self._push_image(self._live_image)
                self.engine.open_audio_span([BOA_ID])
                self._kv_tokens.append(BOA_ID)
        self._audio_pos = self.engine.checkpoint()

    @property
    def supports_images(self) -> bool:
        """Whether this session can put a still image into the KV (Option C layout and an engine with a vision tower)."""
        return (
            self.probe is not None
            and hasattr(self.engine, "push_image")
            and bool(getattr(self.engine, "supports_vision", False))
        )

    @property
    def image_digest(self) -> str | None:
        """Pixel digest of the image on display, if any."""
        return None if self._shown is None else str(self._shown.enc.digest)

    def _shown_unplaced(self) -> bool:
        """The image on display is in no history turn, so the next listening turn has to carry it."""
        shown = self._shown
        return shown is not None and self.supports_images and not any(t.user_image is shown for t in self._history)

    def _push_image(self, shown: ShownImage) -> None:
        used = self.engine.push_image(shown.enc)
        if used != len(shown.kv_items):
            raise ValueError(f"image took {used} KV positions, expected {len(shown.kv_items)}")
        self._kv_tokens.extend(shown.kv_items)

    def _open_prefix_len(self, evt_id: int) -> int:
        """KV positions from the turn start to the first audio frame of the open span."""
        n = len(self.prompt.build_audio_turn_open_ids(evt_id))
        return n if self._live_image is None else n + len(self._live_image.kv_items)

    def _push_frames(self, frames: Sequence[np.ndarray], observe: bool = False) -> int:
        """Append frames to the open span; `observe` also lets the Option C probe hear them."""
        if not frames:
            return 0
        pcm = np.concatenate(frames)
        observe = observe and self.probe is not None
        if observe:
            pushed = self.engine.push_audio_pcm(pcm, flush_pad=False, compute_embeddings=True)
        else:
            pushed = self.engine.push_audio_pcm(pcm, flush_pad=False)
        max_span = self._max_audio_span()
        for _ in range(pushed):
            if self._active_span_tokens >= max_span:
                self._kv_tokens.extend([EOA_ID, BOA_ID])
                self._active_span_tokens = 0
            idx = self._span_audio_total
            self._kv_tokens.append(("audio", self._current_span_id, idx))
            self._active_span_tokens += 1
            self._span_audio_total += 1
        self._audio_pos = self.engine.checkpoint()
        if observe:
            self._observe(pushed)
        return pushed

    def _observe(self, n_frames: int) -> None:
        """Run one probe tick per `step_frames` of the frames just decoded, newest tick last."""
        assert self.probe is not None
        embeddings = self.engine.get_last_n_embeddings(n_frames)
        step = max(1, int(self.cfg.step_frames))
        start, end = 0, n_frames % step or step
        while start < n_frames:
            scores = self.probe.step(self._span_state, embeddings[start:end])
            self._span_scores = self._smooth(scores, self._span_state == PLAYING)
            start, end = end, end + step

    def _smooth(self, scores: dict[int, float], playing: bool) -> dict[int, float]:
        alpha = self.cfg.logit_ema_alpha_playing if playing else self.cfg.logit_ema_alpha_listening
        prev = self._span_scores
        if prev is None or alpha >= 1.0:
            return scores
        return {tid: alpha * val + (1.0 - alpha) * prev[tid] for tid, val in scores.items()}

    def _bias_for(self, playing: bool) -> dict[int, float]:
        bias = self.cfg.playing_bias if playing else self.cfg.listening_bias
        return self.cfg.decision_bias if bias is None else bias

    def _close_span_with_tail(self, tail_ids: Sequence[int], compute_last_logits: bool = True) -> int:
        n = self.engine.close_audio_span(tail_ids, compute_last_logits=compute_last_logits)
        self._kv_tokens.extend(int(t) for t in tail_ids)
        return n

    def _sync_prefix(self, target_prefix_ids: list[int]) -> int:
        """Reuse the longest matching prefix already seated in KV cache before decoding updates."""
        limit = min(len(self._kv_tokens), len(target_prefix_ids))
        lcp = 0
        while lcp < limit:
            cur = self._kv_tokens[lcp]
            if isinstance(cur, tuple) or cur != target_prefix_ids[lcp]:
                break
            lcp += 1
        if lcp < len(self._kv_tokens):
            self._rollback(lcp)
        suffix = target_prefix_ids[lcp:]
        if suffix:
            self._decode_tokens(suffix, compute_last_logits=False)
        return lcp

    def _sync_history_prefix(self) -> int:
        """Sync KV cache to `system_text + history`, preserving live audio embeddings when present."""
        if not any(self._cached_audio(t) or t.user_image is not None for t in self.history):
            prefix = self.prompt.build_prefix_ids(self.system_text, self.history, max_span=self._max_audio_span())
            return self._sync_prefix(prefix)

        max_span = self._max_audio_span()
        # Build flat list of expected items: either `int` token or `("audio_frames", list[np.ndarray])`.
        sys_ids = self.prompt.build_prefix_ids(self.system_text, [], max_span=max_span)
        segments: list[tuple[str, Any]] = [("tokens", sys_ids)]
        for turn in self.history:
            record = self._cached_audio(turn)
            if turn.user_text is None and record is not None:
                open_ids = self.prompt.build_audio_turn_open_ids(turn.evt_id)
                segments.append(("tokens", open_ids[:-1]))  # `<|turn>user\n<EVT>\n`
                if turn.user_image is not None:
                    segments.append(("image", turn.user_image))
                segments.append(("audio", (record.audio_id, record.frames)))
                segments.append(("tokens", [EOA_ID, TURN_END, *self.prompt.nl_ids]))
            else:
                turn_prefix = self.prompt.build_prefix_ids("", [turn], max_span=max_span)
                # Strip system header `[BOS, TURN_START, system\n, TURN_END, \n]`
                sys_empty_len = len(self.prompt.build_prefix_ids("", [], max_span=max_span))
                user_and_model = turn_prefix[sys_empty_len:]
                if turn.user_image is None:
                    segments.append(("tokens", user_and_model))
                else:
                    ((first, end),) = find_image_spans(user_and_model)
                    segments.append(("tokens", user_and_model[:first]))
                    segments.append(("image", turn.user_image))
                    segments.append(("tokens", user_and_model[end:]))
                continue

            model_ids = self.prompt.build_prefix_ids(
                "",
                [HistoryTurn(user_text="", ai_text=turn.ai_text, evt_id=turn.evt_id, ai_action_id=turn.ai_action_id)],
                max_span=max_span,
            )
            sys_empty_len = len(self.prompt.build_prefix_ids("", [], max_span=max_span))
            # Skip `[TURN_START, *user_nl_ids, TURN_END, *nl_ids]` for empty user_text
            empty_user_len = len(self.prompt.user_nl_ids) + len(self.prompt.nl_ids) + 2
            segments.append(("tokens", model_ids[sys_empty_len + empty_user_len :]))

        # Match LCP across token and live-audio segments
        kv_pos = 0
        seg_idx = 0
        seg_offset = 0
        while seg_idx < len(segments):
            kind, payload = segments[seg_idx]
            if kind == "tokens":
                toks: list[int] = payload
                while seg_offset < len(toks) and kv_pos < len(self._kv_tokens):
                    cur = self._kv_tokens[kv_pos]
                    if isinstance(cur, tuple) or cur != toks[seg_offset]:
                        break
                    kv_pos += 1
                    seg_offset += 1
                if seg_offset < len(toks):
                    break
                seg_idx += 1
                seg_offset = 0
            elif kind == "image":
                items = payload.kv_items
                end = kv_pos + len(items)
                if end > len(self._kv_tokens) or tuple(self._kv_tokens[kv_pos:end]) != items:
                    break
                kv_pos = end
                seg_idx += 1
                seg_offset = 0
            else:
                audio_id, frames = payload
                n_frames = len(frames)
                n_splits = (n_frames - 1) // max_span if n_frames > 0 else 0
                expected_len = 1 + n_frames + 2 * n_splits  # BOA + frames + splits*(EOA, BOA)
                if kv_pos + expected_len > len(self._kv_tokens):
                    break
                matched = True
                pos = kv_pos
                if self._kv_tokens[pos] != BOA_ID:
                    matched = False
                else:
                    pos += 1
                    active = 0
                    for idx in range(n_frames):
                        if active >= max_span:
                            if self._kv_tokens[pos] != EOA_ID or self._kv_tokens[pos + 1] != BOA_ID:
                                matched = False
                                break
                            pos += 2
                            active = 0
                        cur = self._kv_tokens[pos]
                        if cur != ("audio", audio_id, idx):
                            matched = False
                            break
                        pos += 1
                        active += 1
                if not matched:
                    break
                kv_pos = pos
                seg_idx += 1
                seg_offset = 0

        if kv_pos < len(self._kv_tokens):
            self._rollback(kv_pos)

        # Decode remaining suffix
        while seg_idx < len(segments):
            kind, payload = segments[seg_idx]
            if kind == "tokens":
                rem = payload[seg_offset:]
                if rem:
                    self._decode_tokens(rem, compute_last_logits=False)
                seg_offset = 0
            elif kind == "image":
                self._push_image(payload)
            else:
                audio_id, frames = payload
                self._current_span_id = audio_id
                self._span_audio_total = 0
                self._active_span_tokens = 0
                self.engine.open_audio_span([BOA_ID])
                self._kv_tokens.append(BOA_ID)
                self._push_frames(frames)
                self.engine.close_audio_span((), compute_last_logits=False)
            seg_idx += 1
        return kv_pos

    def _turn_tokens_estimate(self, turn: HistoryTurn) -> int:
        """KV tokens one history turn takes: its audio frames, or its text, plus the reply and markers."""
        max_span = self._max_audio_span()
        empty = len(self.prompt.build_prefix_ids("", [], max_span=max_span))
        record = self._cached_audio(turn)
        # Why counted from the pushed rows: the placeholder ids stand in for them only in length estimates.
        image_kv = 0
        if turn.user_image is not None:
            image_kv = len(turn.user_image.kv_items)
            turn = replace(turn, user_image_n_tokens=None, user_image=None)
        if turn.user_text is None and record is not None:
            n = len(record.frames)
            as_text = replace(turn, user_text="", user_audio_n_tokens=None)
            splits = (n - 1) // max_span if n else 0
            return image_kv + n + 2 * splits + len(self.prompt.build_prefix_ids("", [as_text], max_span=max_span)) - empty
        return image_kv + len(self.prompt.build_prefix_ids("", [turn], max_span=max_span)) - empty

    def _trim_history_if_needed(self) -> None:
        while self.engine.cur_pos > self.cfg.ctx_soft_limit and len(self.history) > 2:
            target = min(self.cfg.ctx_trim_target, self.cfg.ctx_soft_limit)
            excess = self.engine.cur_pos - target
            # Why one sync after dropping several turns: each sync decodes the remaining history again.
            while excess > 0 and len(self.history) > 2:
                dropped = self.history.pop(0)
                self._history_audio.pop(id(dropped), None)
                excess -= self._turn_tokens_estimate(dropped)
                if dropped.user_image is not None and dropped.user_image is self._shown:
                    excess += self._rehome_shown_image()
            self._sync_history_prefix()

    def start(self, playing: bool = False, keep_image: bool = False) -> None:
        """Reset KV cache, decode system + history, and open the first listening (or playing) span.

        `keep_image` is for a rebuild after a failure: the image on display stays and the turn that opens
        carries it. A new session or connection starts without one; the client shows it again.
        """
        self.engine.reset()
        self._kv_tokens.clear()
        self._live_image = None
        if not keep_image:
            self._shown = None
            self._strip_history_images()
        # Re-adopt so that turns appended in place are checked for missing audio too.
        self.history = self.history
        self.committed_turn_id = None
        self._quarantined_playback = False
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames.clear()
        self.playing = bool(playing)
        self._playback_turn = self.history[-1] if self.playing and self.history else None
        self.speech_seen_in_span = False
        self.post_speech_idle_ticks = 0
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._reset_playing_speech()
        self._yield_followup_pending = False

        self._sync_history_prefix()
        self._turn_start = self.engine.checkpoint()
        self._open_span(EVT_PLAYING if self.playing else EVT_LISTENING)

    def _strip_history_images(self) -> bool:
        changed = False
        for i, turn in enumerate(self.history):
            if turn.user_image is not None:
                self._replace_turn(i, replace(turn, user_image=None, user_image_n_tokens=None))
                changed = True
        return changed

    def show_image(self, enc: Any) -> int:
        """Put an encoded image on display; returns the KV positions it takes.

        While listening, the open user turn is rebuilt image first, then the audio heard so far, with the
        latches and counts of the utterance kept. During a reply or playback only the display changes: the
        next listening turn carries the image.
        """
        if not self.supports_images:
            raise TypeError("this session cannot take images (needs Option C and a vision-capable engine)")
        uid = next(self._image_uids)
        n = len(enc.before_ids) + int(enc.n_tokens) + len(enc.after_ids)
        shown = ShownImage(uid, enc, tuple(("image", uid, k, n) for k in range(n)))
        live = self._suspend_live_state()
        before, self._shown = self._shown, shown
        if live is not None and not live.playing:
            try:
                self._restore_live_state(live, exact=True)
            except Exception:
                self._shown = before  # the caller is told it failed, so the rebuild must not show it
                raise
        return n

    def clear_image(self) -> None:
        """Take the image off display and out of the KV: the live turn and the history turns lose it."""
        if self._shown is None and not any(t.user_image is not None for t in self.history):
            return
        live = self._suspend_live_state()
        self._shown = None
        stripped = self._strip_history_images()
        if live is not None and (stripped or self._live_image is not None):
            if live.playing:
                self._playing_frames.clear()  # in the snapshot; the restore adds only what arrived after it
            self._restore_live_state(live, exact=True)

    def _reset_playing_speech(self) -> None:
        self._playing_frames.clear()
        self.speech_seen_in_playing_span = False
        self.playing_speech_onset_idx = None
        self._playing_speech_run = 0
        self._playing_speech_confirmed = False
        self._yield_streak = 0
        self._yield_awaiting_stop = False

    def _note_playing_idle(self) -> None:
        self._yield_streak = 0
        self._playing_speech_run = 0
        # Why not keep it for the rest of the playback: a backchannel that ended would count as speech
        # in progress when a single voiced tick follows it.
        self._playing_speech_confirmed = False

    def _note_playing_speech(self, pre_len: int) -> None:
        """Record a non-idle playback tick; it counts as speech only after the onset confirmation."""
        self.speech_seen_in_playing_span = True
        if self.playing_speech_onset_idx is None:
            self.playing_speech_onset_idx = pre_len
        self._playing_speech_run += 1
        if self._playing_speech_run >= max(1, int(self.cfg.speech_onset_confirm_ticks)):
            self._playing_speech_confirmed = True

    def _drop_audio_turns_over_cap(self) -> bool:
        """Drop the oldest turns heard as raw audio beyond `max_audio_history_turns`, whole; whether any went."""
        cap = self.cfg.max_audio_history_turns
        if cap is None:
            return False
        cap = max(0, int(cap))
        audio_idx = [i for i, t in enumerate(self.history) if t.user_text is None and self._cached_audio(t) is not None]
        over = audio_idx[: max(0, len(audio_idx) - cap)]
        shown_gone = False
        for i in reversed(over):
            dropped = self.history.pop(i)
            self._history_audio.pop(id(dropped), None)
            shown_gone = shown_gone or (dropped.user_image is not None and dropped.user_image is self._shown)
        if shown_gone:
            self._rehome_shown_image()
        return bool(over)

    def _rehome_shown_image(self) -> int:
        """The turn that held the image on display left: put it on the oldest turn still there; KV positions added.

        Why the oldest and not the next turn: it stays in front of the whole conversation it was shown for.
        With no turn left it stays unplaced, and the next listening turn carries it.
        """
        shown = self._shown
        if shown is None or not self.history or any(t.user_image is shown for t in self.history):
            return 0
        head = self.history[0]
        replaced = len(head.user_image.kv_items) if head.user_image is not None else 0
        self._replace_turn(0, replace(head, user_image=shown, user_image_n_tokens=shown.enc.n_tokens))
        return len(shown.kv_items) - replaced

    def _enforce_image_cap(self, reserve: int = 0) -> bool:
        """Strip the oldest images from history beyond `max_images` (counting `reserve` for the live turn's); whether any went."""
        cap = self.cfg.max_images
        if cap is None:
            return False
        held = [i for i, t in enumerate(self.history) if t.user_image is not None]
        over = len(held) + reserve - max(0, int(cap))
        changed = False
        for i in held:
            if over <= 0:
                break
            turn = self.history[i]
            if turn.user_image is self._shown:
                continue  # the one on display is never the one that goes
            self._replace_turn(i, replace(turn, user_image=None, user_image_n_tokens=None))
            over -= 1
            changed = True
        return changed

    def _image_reserve(self, evt_id: int) -> int:
        return 1 if evt_id == EVT_LISTENING and self._shown_unplaced() else 0

    def _open_new_turn(self, evt_id: int) -> None:
        self._drop_audio_turns_over_cap()
        self._enforce_image_cap(self._image_reserve(evt_id))
        self._trim_history_if_needed()
        self._sync_history_prefix()
        self._turn_start = self.engine.checkpoint()
        self._open_span(evt_id)

    def _drop_idle_span(self, evt_id: int) -> None:
        """Rewind an empty idle span while keeping the last 480 ms comfort/speech lead-in."""
        keep = self._listening_frames[-self.cfg.idle_lookback_frames :] if self.cfg.idle_lookback_frames > 0 else []
        if self.probe is None:
            self._rollback(self._turn_start)
            self._open_span(evt_id)
        else:
            # Why not decode the unchanged open prefix again: a text-shaped batch between audio
            # batches makes llama.cpp rebuild its graph twice on every idle tick.
            self._rollback(self._turn_start + self._open_prefix_len(evt_id))
            self._open_span(evt_id, prefix_in_kv=True)
        if keep:
            self._push_frames(keep, observe=True)
        self._listening_frames = list(keep)

    def _probe_current_span(
        self,
        allowed: Sequence[int],
        force_decision: int | None = None,
        auto: bool = True,
    ) -> tuple[int, int, dict[int, float]]:
        if self.probe is None:
            saved_audio_tokens = self.engine.audio_span_tokens
            tail = self.prompt.build_probe_tail_ids()
            self._close_span_with_tail(tail, compute_last_logits=True)
            logits: Any = self.engine.get_last_logits()
            alpha = self.cfg.logit_ema_alpha_playing if self.playing else self.cfg.logit_ema_alpha_listening
            if alpha < 1.0:
                ids = sorted(ALLOWED_DECISION_IDS)
                logits = self._smooth({tid: float(logits[tid]) for tid in ids}, self.playing)
                self._span_scores = logits
            self._last_saved_audio_tokens = saved_audio_tokens
        else:
            logits = self._span_scores
        summary = _extract_logits_summary(logits, allowed)
        if _scores_are_finite(logits, allowed):
            raw_dec = pick_decision(logits, allowed, self._bias_for(self.playing))
        else:
            # Why not let `pick_decision` see NaN: it returns `allowed[0]`, which is `ACT_SPEAK`.
            # Why not IDLE after speech: idle ticks add up to the fallback reply.
            raw_dec = ACT_LISTEN if not self.playing and self.speech_seen_in_span else ACT_IDLE
            # NaN stays in the EMA and in the recurrent state until both are cleared.
            self._span_scores = None
            if self.probe is not None:
                self.probe.reset_state(self._span_state)
        default_dec = raw_dec if auto else ACT_LISTEN
        dec = int(force_decision) if force_decision is not None else default_dec
        return dec, raw_dec, summary

    def _resume_span_after_probe(self) -> None:
        """Rewind the transient probe tail so the audio span accepts further frames."""
        if self.probe is not None:
            return  # Option C reads hidden states in place: the span was never closed.
        self._rollback(self._audio_pos)
        self.engine.in_audio_span = True
        self.engine.audio_span_tokens = self._last_saved_audio_tokens

    def _seal_span_for_reply(self) -> None:
        """Option C: close the span with the stock generation prompt once `ACT_SPEAK` is confirmed.

        In control-token mode the probe tail that chose `ACT_SPEAK` is already in the KV.
        """
        if self.probe is None:
            return
        set_embeddings = getattr(self.engine, "set_embeddings", None)
        if set_embeddings is not None:
            set_embeddings(False)
        self._close_span_with_tail(self.prompt.build_probe_tail_ids(), compute_last_logits=True)

    def step_audio(
        self,
        pcm_chunk: np.ndarray,
        force_decision: int | None = None,
        auto: bool = True,
        veto_listen_if_unheard: bool = False,
        veto_speak: bool = False,
    ) -> ProbeResult | None:
        """Append 16 kHz PCM into the active audio span and evaluate turn-taking FSM rules.

        `veto_listen_if_unheard`: the caller knows this span has had nothing but silence, so a probe
        LISTEN before any speech was latched is handled as IDLE, rewinding the span. Why here and not
        in the caller: only the session may rewind its KV and its listening state.
        `veto_speak`: the tick holds sound; a probe SPEAK is held back as LISTEN for one tick.
        """
        resume_yield = self.playing and self._yield_awaiting_stop
        if not self.engine.in_audio_span and not resume_yield:
            raise RuntimeError("Audio span is closed; open a turn before stepping audio")
        frames, self._pending_pcm = _to_floor_frames(pcm_chunk, self._pending_pcm, self._rng, self.playing)
        if not frames:
            return None
        if resume_yield:
            # The user keeps talking until the client confirms the stop: keep listening to them.
            self._resume_span_after_probe()
            self._yield_awaiting_stop = False

        evt_id = EVT_PLAYING if self.playing else EVT_LISTENING
        if self.playing:
            pre_len = len(self._playing_frames)
            self._playing_frames.extend(frames)
            allowed = PLAYING_ALLOWED
        else:
            pre_len = len(self._listening_frames)
            self._listening_frames.extend(frames)
            allowed = YIELD_FOLLOWUP_ALLOWED if self._yield_followup_pending else USER_TURN_ALLOWED

        self._push_frames(frames, observe=True)
        dec, raw_dec, summary = self._probe_current_span(allowed, force_decision=force_decision, auto=auto)
        audio_tokens = self._span_audio_total
        self._yield_followup_pending = False

        if self.playing:
            if dec == ACT_IDLE:
                self._note_playing_idle()
                self._resume_span_after_probe()
            elif dec == ACT_LISTEN:
                self._yield_streak = 0
                self._note_playing_speech(pre_len)
                self._resume_span_after_probe()
            elif dec == ACT_YIELD:
                self._yield_streak += 1
                self._note_playing_speech(pre_len)
                if self._yield_streak < max(1, int(self.cfg.yield_confirm_ticks)):
                    self._resume_span_after_probe()
                    return ProbeResult(ACT_LISTEN, raw_dec, summary, audio_tokens_in_turn=audio_tokens)
                self._yield_streak = 0
                self._playing_speech_confirmed = True
                self._yield_awaiting_stop = True
            return ProbeResult(dec, raw_dec, summary, audio_tokens_in_turn=audio_tokens)

        # EVT_LISTENING state machine
        if dec == ACT_SPEAK and veto_speak and force_decision is None and not self._speak_held:
            # Why once: a probe that keeps saying SPEAK over sound must still get its reply (+240 ms at most).
            self._speak_held = True
            self._speak_streak = 0
            dec = ACT_LISTEN
            held = True
        else:
            held = False
            if dec != ACT_SPEAK:
                self._speak_held = False
        muted = (
            dec == ACT_LISTEN
            and not held
            and veto_listen_if_unheard
            and force_decision is None
        )
        if muted:
            # Why drop a latch too: the caller says nothing but silence was heard, so the latch can only
            # come from the probe answering LISTEN to silence (a real utterance is never vetoed).
            dec = ACT_IDLE
            self.speech_seen_in_span = False

        if dec == ACT_LISTEN:
            self._speak_streak = 0
            self._listen_onset_streak += 1
            if self._listen_onset_streak >= max(1, int(self.cfg.speech_onset_confirm_ticks)):
                self.speech_seen_in_span = True
            self.post_speech_idle_ticks = 0
            self._resume_span_after_probe()
            return ProbeResult(dec, raw_dec, summary, audio_tokens_in_turn=audio_tokens, speak_held=held)

        if dec == ACT_IDLE:
            self._speak_streak = 0
            self._listen_onset_streak = 0
            if not self.speech_seen_in_span:
                self._drop_idle_span(evt_id)
                return ProbeResult(
                    dec,
                    raw_dec,
                    summary,
                    dropped_idle=True,
                    audio_tokens_in_turn=self._span_audio_total,
                    muted=muted,
                )

            # P0-4: never drop user speech already heard in this span.
            self.post_speech_idle_ticks += 1
            if self.post_speech_idle_ticks >= self.cfg.post_speech_idle_fallback_ticks:
                self.post_speech_idle_ticks = 0
                self._seal_span_for_reply()
                return ProbeResult(
                    ACT_SPEAK,
                    raw_dec,
                    summary,
                    dropped_idle=False,
                    fallback_speak=True,
                    audio_tokens_in_turn=audio_tokens,
                )
            self._resume_span_after_probe()
            return ProbeResult(ACT_LISTEN, raw_dec, summary, dropped_idle=False, audio_tokens_in_turn=audio_tokens)

        # ACT_SPEAK: require consecutive ticks if speak_confirm_ticks > 1; otherwise leave probe tail in KV.
        self._listen_onset_streak = 0
        self._speak_streak += 1
        if self._speak_streak < max(1, int(self.cfg.speak_confirm_ticks)):
            self.post_speech_idle_ticks = 0
            self._resume_span_after_probe()
            return ProbeResult(ACT_LISTEN, raw_dec, summary, audio_tokens_in_turn=audio_tokens)
        self._speak_streak = 0
        self._speak_held = False
        self.post_speech_idle_ticks = 0
        self._seal_span_for_reply()
        return ProbeResult(ACT_SPEAK, raw_dec, summary, audio_tokens_in_turn=audio_tokens)

    def _run_in_gen_playing_probe(
        self,
        new_frames: Sequence[np.ndarray],
        pre_len: int,
    ) -> tuple[bool, np.ndarray | None]:
        """Speculatively evaluate `EVT_PLAYING` mid-generation (P0-3) and rollback if continuing."""
        gen_pos = self.engine.checkpoint()
        open_ids = self.prompt.build_in_gen_playing_probe_open_ids()
        saved_span_id = self._current_span_id
        saved_audio_total = self._span_audio_total
        saved_active_tokens = self._active_span_tokens
        saved_engine_tokens = self.engine.audio_span_tokens

        self._span_seq += 1
        self._current_span_id = self._span_seq
        self._span_audio_total = 0
        self._active_span_tokens = 0
        self.engine.open_audio_span(open_ids)
        self._kv_tokens.extend(open_ids)
        if self.probe is None:
            self._push_frames(self._playing_frames)
            self._close_span_with_tail(self.prompt.build_probe_tail_ids(), compute_last_logits=True)
            scores = self.engine.get_last_logits()
        else:
            # The speculative span replays all playback audio, so the head starts from zero.
            saved_state, saved_scores = self._span_state, self._span_scores
            self._span_state, self._span_scores = PLAYING, None
            self.probe.reset_state(PLAYING)
            self._push_frames(self._playing_frames, observe=True)
            scores = self._span_scores
            self.probe.reset_state(PLAYING)
            self._span_state, self._span_scores = saved_state, saved_scores
        # Non-finite scores must not interrupt the reply.
        finite = _scores_are_finite(scores, PLAYING_ALLOWED)
        dec = pick_decision(scores, PLAYING_ALLOWED, self._bias_for(True)) if finite else ACT_IDLE
        self._rollback(gen_pos)
        self.engine.audio_span_tokens = saved_engine_tokens
        self._current_span_id = saved_span_id
        self._span_audio_total = saved_audio_total
        self._active_span_tokens = saved_active_tokens

        if dec == ACT_IDLE:
            self._note_playing_idle()
            return False, None

        self._note_playing_speech(pre_len)
        if dec != ACT_YIELD:
            self._yield_streak = 0
            return False, None
        self._yield_streak += 1
        if self._yield_streak < max(1, int(self.cfg.yield_confirm_ticks)):
            return False, None
        self._yield_streak = 0
        self._playing_speech_confirmed = True
        onset = max(0, (self.playing_speech_onset_idx or 0) - self.cfg.playing_carryover_preroll_frames)
        carry = np.concatenate(self._playing_frames[onset:]) if self._playing_frames[onset:] else None
        return True, carry

    def _history_text_tail(self) -> list[int]:
        """Text token ids at the end of the KV, audio frames left out, for the repetition window."""
        n = int(self.cfg.repeat_last_n)
        if not self.cfg.cross_turn_repeat_penalty or n == 0:
            return []
        tail: list[int] = []
        limit = n if n > 0 else len(self._kv_tokens)
        for item in reversed(self._kv_tokens):
            if isinstance(item, tuple):
                continue
            tail.append(int(item))
            if len(tail) >= limit:
                break
        tail.reverse()
        return tail

    def _generate_tokens_loop(
        self,
        on_clause: Callable[[str], None] | None = None,
        pop_incoming_pcm: Callable[[], np.ndarray | None] | None = None,
        on_token: Callable[[str], None] | None = None,
        probe_gate: Callable[[np.ndarray], bool] | None = None,
    ) -> GenerateResult:
        gen_tokens: list[int] = []
        clause_buf = ""
        full_pieces: list[str] = []
        first_clause_sent = False
        pending_gen_pcm = np.zeros(0, dtype=np.float32)
        unprobed_frames: list[np.ndarray] = []
        cur_logits: np.ndarray | None = None
        # Why once per reply: the text before the reply cannot change while it is written.
        history_tail = self._history_text_tail()

        def _flush_clause(force: bool = False) -> bool:
            nonlocal clause_buf, first_clause_sent
            text = clause_buf.strip()
            if not text:
                if force:
                    clause_buf = ""
                return False
            if on_clause is not None:
                on_clause(text)
            clause_buf = ""
            first_clause_sent = True
            return True

        while len(gen_tokens) < self.cfg.max_voice_tokens:
            logits = cur_logits if cur_logits is not None else self.engine.get_last_logits()
            cur_logits = None
            tok = _sample_reply_token(
                logits,
                forbidden_ids=self.forbidden_ids,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                recent_token_ids=history_tail + gen_tokens if history_tail else gen_tokens,
                repeat_penalty=self.cfg.repeat_penalty,
                repeat_last_n=self.cfg.repeat_last_n,
                rng=self._rng,
                presence_penalty=self.cfg.presence_penalty,
            )
            if tok == TURN_END or self.engine.is_eog(tok):
                _flush_clause(force=True)
                self._decode_tokens([TURN_END], compute_last_logits=False)
                return GenerateResult("".join(full_pieces).strip(), gen_tokens, interrupted=False, stopped_reason="eog")

            gen_tokens.append(tok)
            self._decode_tokens([tok], compute_last_logits=True)
            piece = self.engine.token_to_piece(tok, special=False)
            full_pieces.append(piece)
            clause_buf += piece
            if on_token is not None and piece:
                on_token(piece)

            if has_token_ngram_loop(gen_tokens) or has_sentence_repetition_loop("".join(full_pieces)):
                _flush_clause(force=True)
                self._decode_tokens([TURN_END], compute_last_logits=False)
                return GenerateResult("".join(full_pieces).strip(), gen_tokens, interrupted=False, stopped_reason="loop")

            char_limit = 30 if first_clause_sent else 18
            punct_min = 4 if first_clause_sent else 5
            flushed_now = len(clause_buf) >= char_limit or (
                len(clause_buf) >= punct_min and bool(_CLAUSE_PUNCT_RE.search(clause_buf))
            )
            if flushed_now:
                _flush_clause()

            # P0-3: once first TTS clause is out, check buffered incoming PCM at clause / interval boundaries.
            if first_clause_sent and pop_incoming_pcm is not None and (
                flushed_now or (len(gen_tokens) % max(1, self.cfg.in_gen_probe_token_interval) == 0)
            ):
                raw_pcm = pop_incoming_pcm()
                if raw_pcm is not None and raw_pcm.size > 0:
                    new_f, pending_gen_pcm = _to_floor_frames(raw_pcm, pending_gen_pcm, self._rng, playing=True)
                    if new_f:
                        pre_len = len(self._playing_frames)
                        self._playing_frames.extend(new_f)
                        if probe_gate is not None and not probe_gate(raw_pcm):
                            # Why keep the frames but skip the probe: a later probe replays all of
                            # `_playing_frames`, and silence cannot be a barge-in.
                            self._note_playing_idle()
                            unprobed_frames.clear()
                        else:
                            unprobed_frames.extend(new_f)
                        if len(unprobed_frames) >= self.cfg.step_frames:
                            # Cache current logits before speculative rollback (`llama_memory_seq_rm` clears KV only).
                            saved_logits = self.engine.get_last_logits()
                            yielded, carry = self._run_in_gen_playing_probe(unprobed_frames, pre_len)
                            unprobed_frames.clear()
                            if yielded:
                                _flush_clause(force=True)
                                return GenerateResult(
                                    "".join(full_pieces).strip(),
                                    gen_tokens,
                                    interrupted=True,
                                    carryover_pcm=carry,
                                    stopped_reason="yield",
                                )
                            cur_logits = saved_logits

        _flush_clause(force=True)
        self._decode_tokens([TURN_END], compute_last_logits=False)
        return GenerateResult("".join(full_pieces).strip(), gen_tokens, interrupted=False, stopped_reason="max_tokens")

    def generate_reply(
        self,
        on_clause: Callable[[str], None] | None = None,
        pop_incoming_pcm: Callable[[], np.ndarray | None] | None = None,
        on_token: Callable[[str], None] | None = None,
        probe_gate: Callable[[np.ndarray], bool] | None = None,
    ) -> GenerateResult:
        """Decode `ACT_SPEAK (12)` (P0-1) and sample reply text with optional P0-3 probes.

        Option C samples straight from the sealed generation prompt: no control token is decoded.
        `on_token` gets each sampled piece as it is decoded. `probe_gate` is asked about the PCM
        popped mid-generation; `False` keeps the audio without spending a P0-3 probe on it.
        """
        if self.engine.in_audio_span:
            raise RuntimeError("Audio span must be closed at probe tail before calling generate_reply()")
        self._reset_playing_speech()
        if self.probe is None:
            self._decode_tokens([ACT_SPEAK], compute_last_logits=True)
        return self._generate_tokens_loop(
            on_clause=on_clause, pop_incoming_pcm=pop_incoming_pcm, on_token=on_token, probe_gate=probe_gate
        )

    def _is_unfit_reply(self, ai_text: str, earlier: Sequence[HistoryTurn]) -> bool:
        """Whether a reply is one that the quarantine keeps out of history."""
        if self.cfg.quarantine_escape_replies and is_escape_reply(ai_text):
            return True
        recent = [t.ai_text for t in earlier[-_REPEAT_LOOKBACK_TURNS:]]
        return self.cfg.quarantine_repeat_replies and is_repeat_reply(ai_text, recent)

    def enter_playing(
        self,
        user_turn_text: str | None,
        user_audio_n_tokens: int | None,
        ai_text: str,
        initial_playing_pcm: np.ndarray | None = None,
    ) -> None:
        """Commit completed turn to history and open `EVT_PLAYING` audio monitoring."""
        if self.engine.in_audio_span:
            # No reply was probed for this span: drop it, and history replays the turn's audio.
            self._rollback(self._turn_start)
        # Audio that arrived while the reply was being generated belongs to this playback.
        heard_in_generation = [] if self.playing else list(self._playing_frames)
        turn = HistoryTurn(
            user_text=user_turn_text,
            user_audio_n_tokens=user_audio_n_tokens,
            ai_text=ai_text,
            evt_id=EVT_LISTENING,
            ai_action_id=ACT_SPEAK if user_turn_text is None and self.probe is None else None,
        )
        # Why only answers to speech: the loops came from audio the model failed to ground, and a typed
        # comment may well be about noise or English.
        quarantine = user_turn_text is None and self._is_unfit_reply(ai_text, self.history)
        if quarantine:
            # Why not commit: the turn would stay in KV and history, and the next reply would copy it.
            self.committed_turn_id = None
            self.quarantined_turns += 1
        else:
            self._commit_turn(turn)
        self._playback_turn = None if quarantine else self.history[-1]
        # Why before the fast path below: it appends to the KV as it is, which still holds a dropped turn.
        dropped_old_audio = self._drop_audio_turns_over_cap()
        # Why the same flag: a stripped image changes history behind the turn the fast path appends to.
        dropped_old_audio = self._enforce_image_cap() or dropped_old_audio
        self._quarantined_playback = quarantine
        self.playing = True
        self.speech_seen_in_span = False
        self.post_speech_idle_ticks = 0
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._yield_streak = 0
        self._yield_awaiting_stop = False
        self._speak_held = False
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames.clear()
        if (
            not quarantine
            and not dropped_old_audio
            and self.probe is None
            and user_turn_text is None
            and not self.engine.in_audio_span
            and bool(self._kv_tokens)
            and self._kv_tokens[-1] == TURN_END
            and self.engine.cur_pos <= self.cfg.ctx_soft_limit
        ):
            self._decode_tokens(self.prompt.nl_ids, compute_last_logits=False)
            self._turn_start = self.engine.checkpoint()
            self._open_span(EVT_PLAYING)
        else:
            self._open_new_turn(EVT_PLAYING)
        self._push_frames(heard_in_generation, observe=True)
        if initial_playing_pcm is not None and initial_playing_pcm.size > 0:
            new_f, self._pending_pcm = _to_floor_frames(
                initial_playing_pcm, self._pending_pcm, self._rng, playing=True
            )
            self._playing_frames.extend(new_f)
            self._push_frames(new_f, observe=True)

    def amend_interrupted_reply(self, spoken_prefix: str) -> bool:
        """Record what was heard of a reply that P0-3 cut off while it was still being written.

        The session is already listening to the barge-in by then, so the live span is rebuilt on the
        amended history.
        """
        if self.playing or not spoken_prefix or not self.history or self.history[-1].ai_text:
            return False
        if self._is_unfit_reply(spoken_prefix, self.history[:-1]):
            return False
        live = self._suspend_live_state()
        self._replace_turn(len(self.history) - 1, replace(self.history[-1], ai_text=spoken_prefix))
        if live is not None:
            self._restore_live_state(live)
        return True

    def replace_last_user_audio_with_asr(self, asr_text: str) -> bool:
        """Substitute the latest audio-placeholder history turn with finished CPU ASR text."""
        for idx in range(len(self.history) - 1, -1, -1):
            turn = self.history[idx]
            if turn.user_text is None and turn.user_audio_n_tokens is not None:
                self._replace_turn(idx, replace(turn, user_text=asr_text))
                return True
        return False

    def note_asr_text(self, turn_id: int, asr_text: str) -> bool:
        """Remember the transcript of an audio turn without changing what the model hears of it."""
        for turn in self.history:
            record = self._cached_audio(turn)
            if record is not None and record.audio_id == turn_id:
                record.asr_text = asr_text
                return True
        return False

    def text_history(self) -> list[HistoryTurn]:
        """History as text only, using remembered transcripts for audio turns; turns without text are left out."""
        out: list[HistoryTurn] = []
        for t in self.history:
            record = self._cached_audio(t)
            text = t.user_text or (record.asr_text if record is not None else None)
            if text:
                out.append(HistoryTurn(user_text=text, ai_text=t.ai_text, evt_id=t.evt_id))
        return out

    def replace_user_audio_with_asr(self, turn_id: int, asr_text: str) -> bool:
        """Substitute ASR text into the turn reported as `committed_turn_id`, if it is still there."""
        for idx, turn in enumerate(self.history):
            record = self._cached_audio(turn)
            if record is not None and record.audio_id == turn_id:
                self._replace_turn(idx, replace(turn, user_text=asr_text))
                return True
        return False

    def transition_playing_to_listening(
        self,
        spoken_prefix: str,
        triggered_by_yield: bool,
        interrupted_user_text: str | None = None,
        interrupted_user_audio_n_tokens: int | None = None,
    ) -> int:
        """Return to `EVT_LISTENING`, committing `spoken_prefix` and replaying carryover PCM.

        A repeated stop while already listening (no interrupted turn given) changes nothing.
        """
        if not self.playing and interrupted_user_text is None and interrupted_user_audio_n_tokens is None:
            return 0
        unchanged_audio_history = False
        if self.playing and self._quarantined_playback:
            # The quarantined reply is not in history, so what was heard of it must not overwrite the last turn.
            unchanged_audio_history = True
        elif self.playing:
            idx = next((i for i, t in enumerate(self.history) if t is self._playback_turn), None)
            if idx is not None:
                heard = self.history[idx]
                unchanged_audio_history = (
                    idx == len(self.history) - 1 and heard.user_text is None and spoken_prefix == heard.ai_text
                )
                self._replace_turn(idx, replace(heard, ai_text=spoken_prefix))
        else:
            turn = HistoryTurn(
                user_text=interrupted_user_text,
                user_audio_n_tokens=interrupted_user_audio_n_tokens,
                ai_text=spoken_prefix,
                evt_id=EVT_LISTENING,
                ai_action_id=ACT_SPEAK if interrupted_user_text is None and self.probe is None else None,
            )
            self._commit_turn(turn)
        self._quarantined_playback = False
        self._playback_turn = None
        self.playing = False
        self.speech_seen_in_span = False
        self.post_speech_idle_ticks = 0
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._yield_streak = 0
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames.clear()

        # Why only a yield or a run still going: a backchannel that ended while the reply played on is
        # not part of what the user says next, and carried PCM with no latch is dropped as an idle span.
        carry_frames: list[np.ndarray] = []
        if triggered_by_yield or self._playing_speech_run > 0:
            onset = self.playing_speech_onset_idx if self.playing_speech_onset_idx is not None else 0
            start_idx = max(0, onset - self.cfg.playing_carryover_preroll_frames)
            carry_frames = [f.copy() for f in self._playing_frames[start_idx:]]

        # An unconfirmed run is not speech. One still in progress keeps counting while listening,
        # exactly as it would have without the playback boundary; an idle tick has already reset it.
        # Why not carry a run that ended while the reply played on: that was a backchannel, and
        # carrying it made the silence after the reply start an answer nobody asked for.
        heard_speech = self._playing_speech_confirmed and self._playing_speech_run > 0
        self._listen_onset_streak = self._playing_speech_run
        self._reset_playing_speech()
        self._yield_followup_pending = bool(triggered_by_yield)
        if triggered_by_yield or (carry_frames and heard_speech):
            self.speech_seen_in_span = True

        # Why before the fast path: the turn that opens may carry the image on display, and the cap counts it.
        image_stripped = self._enforce_image_cap(self._image_reserve(EVT_LISTENING))
        if unchanged_audio_history and not image_stripped and self.engine.cur_pos <= self.cfg.ctx_soft_limit:
            self._rollback(self._turn_start)
            self._open_span(EVT_LISTENING)
        else:
            self._open_new_turn(EVT_LISTENING)
        if carry_frames:
            self._listening_frames.extend(carry_frames)
            return self._push_frames(carry_frames, observe=True)
        return 0

    def _suspend_live_state(self) -> _LiveState | None:
        """Snapshot the live span (or the reply waiting on it) that a text turn is about to roll back."""
        pending_reply = not self.engine.in_audio_span and not self.playing and bool(self._listening_frames)
        if not (self.engine.in_audio_span or self.playing or pending_reply):
            return None
        return _LiveState(
            playing=self.playing,
            pending_reply=pending_reply,
            frames=list(self._playing_frames if self.playing else self._listening_frames),
            heard=self.speech_seen_in_playing_span,
            onset_idx=self.playing_speech_onset_idx,
            speech_run=self._playing_speech_run,
            speech_confirmed=self._playing_speech_confirmed,
            yield_streak=self._yield_streak,
            speech_seen=self.speech_seen_in_span,
            post_speech_idle=self.post_speech_idle_ticks,
            listen_onset_streak=self._listen_onset_streak,
            speak_streak=self._speak_streak,
            speak_held=self._speak_held,
            yield_followup_pending=self._yield_followup_pending,
        )

    def _restore_live_state(self, live: _LiveState, exact: bool = False) -> None:
        """Rebuild the span that `_suspend_live_state` saw; `exact` also puts the listening latches and counts back."""
        arrived = list(self._playing_frames)
        frames = live.frames + arrived
        self._sync_history_prefix()
        self._open_new_turn(EVT_PLAYING if live.playing else EVT_LISTENING)
        self._push_frames(frames, observe=True)
        if live.playing:
            self._playing_frames = frames
            self.speech_seen_in_playing_span = live.heard
            self.playing_speech_onset_idx = live.onset_idx
            self._playing_speech_run = live.speech_run
            self._playing_speech_confirmed = live.speech_confirmed
            self._yield_streak = live.yield_streak
            return
        self._listening_frames = frames
        if exact:
            self.speech_seen_in_span = live.speech_seen
            self.post_speech_idle_ticks = live.post_speech_idle
            self._listen_onset_streak = live.listen_onset_streak
            self._speak_streak = live.speak_streak
            self._speak_held = live.speak_held
            self._yield_followup_pending = live.yield_followup_pending
        if live.pending_reply:
            # Option C samples from these logits; control mode decodes `ACT_SPEAK` first.
            self._close_span_with_tail(
                self.prompt.build_probe_tail_ids(), compute_last_logits=self.probe is not None
            )

    def generate_text_turn(
        self,
        user_text: str,
        on_clause: Callable[[str], None] | None = None,
        pop_incoming_pcm: Callable[[], np.ndarray | None] | None = None,
    ) -> GenerateResult:
        """Handle a Tofulive text prompt (comment/Thinker) safely with `parse_special=False`.

        The live audio stream resumes afterwards; the text turn itself is not added to history.
        A failed decode raises `TextTurnFailed` when the live stream could be put back, so that only the
        text turn is lost and not what the user was saying.
        """
        live = self._suspend_live_state()
        try:
            self._sync_history_prefix()
            self._turn_start = self.engine.checkpoint()
            open_ids = self.prompt.build_text_turn_open_ids(user_text)
            self._decode_tokens(open_ids, compute_last_logits=True)
            self._reset_playing_speech()
            result = self._generate_tokens_loop(on_clause=on_clause, pop_incoming_pcm=pop_incoming_pcm)
        except (RuntimeError, ValueError) as exc:
            if live is None:
                raise
            # Why from an empty KV: the failed batch may have left cells that `_kv_tokens` does not know.
            self.engine.reset()
            self._kv_tokens.clear()
            self._restore_live_state(live)
            raise TextTurnFailed(str(exc)) from exc
        if live is not None:
            self._restore_live_state(live)
        return result
