"""Full-duplex conversation state machine (`v09`) enforcing P0-1..P0-5, LCP reuse, and carryover."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from . import audio_dsp as dsp
from .protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    BOA_ID,
    EOA_ID,
    EVT_LISTENING,
    EVT_PLAYING,
    MAX_AUDIO_SPAN_TOKENS,
    PLAYING_ALLOWED,
    STEP_FRAMES,
    TURN_END,
    USER_TURN_ALLOWED,
    YIELD_FOLLOWUP_ALLOWED,
    HistoryTurn,
    PromptBuilder,
    build_forbidden_gen_ids,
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
    decision_bias: dict[int, float] = field(default_factory=dict)
    ctx_soft_limit: int = 6400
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


@dataclass
class GenerateResult:
    """Outcome of generating an AI reply after `ACT_SPEAK` or a text turn."""

    text: str
    token_ids: list[int]
    interrupted: bool = False
    carryover_pcm: np.ndarray | None = None
    stopped_reason: str = "eog"


_CLAUSE_PUNCT_RE = re.compile(r"[、。！？!?]$")


def _extract_logits_summary(logits: np.ndarray, allowed: Sequence[int]) -> dict[int, float]:
    return {int(tid): round(float(logits[int(tid)]), 4) for tid in allowed}


def _to_floor_frames(
    pcm_chunk: np.ndarray,
    pending_tail: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Apply comfort floor (P0-5) and slice into exact 40 ms (640-sample) frames."""
    arr = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return [], pending_tail
    protected = dsp.ensure_comfort_floor(arr, rng)
    buf = np.concatenate([pending_tail, protected]) if pending_tail.size else protected
    n_frames = buf.size // AUDIO_FRAME_SAMPLES
    frames = [buf[i * AUDIO_FRAME_SAMPLES : (i + 1) * AUDIO_FRAME_SAMPLES].copy() for i in range(n_frames)]
    rem = buf[n_frames * AUDIO_FRAME_SAMPLES :].copy()
    return frames, rem


class DuplexSession:
    """Manage Gemma 4 KV prefix reuse, FSM probes, P0-1..P0-5 guards, and text/voice replies."""

    def __init__(
        self,
        engine: AudioEngineLike,
        system_text: str = "",
        history: Sequence[HistoryTurn] | None = None,
        cfg: SessionConfig | None = None,
        seed: int = 20261213,
    ) -> None:
        self.engine = engine
        self.cfg = cfg or SessionConfig()
        self.prompt = PromptBuilder(engine.tokenize)
        self.forbidden_ids = build_forbidden_gen_ids(engine.tokenize, int(engine.vocab_size))
        self._rng = np.random.default_rng(seed)

        self.system_text: str = system_text
        self.history: list[HistoryTurn] = list(history or [])
        self.playing: bool = False

        self.speech_seen_in_span: bool = False
        self.post_speech_idle_ticks: int = 0
        self.speech_seen_in_playing_span: bool = False
        self.playing_speech_onset_idx: int | None = None
        self._yield_followup_pending: bool = False
        self._listen_onset_streak: int = 0
        self._speak_streak: int = 0
        self._yield_streak: int = 0

        self._turn_start: int = 0
        self._audio_pos: int = 0
        self._span_seq: int = 0
        self._current_span_id: int = 0
        self._span_audio_total: int = 0
        self._active_span_tokens: int = 0

        self._kv_tokens: list[Any] = []
        self._history_audio_frames: dict[int, list[np.ndarray]] = {}
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames: list[np.ndarray] = []
        self._playing_frames: list[np.ndarray] = []

    def trace_tokens(self) -> list[int]:
        """Return KV token IDs substituting `AUDIO_PAD_ID` for audio frame entries (for tests)."""
        return [AUDIO_PAD_ID if isinstance(x, tuple) else int(x) for x in self._kv_tokens]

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

    def _open_span(self, evt_id: int) -> None:
        self._span_seq += 1
        self._current_span_id = self._span_seq
        self._span_audio_total = 0
        self._active_span_tokens = 0
        open_ids = self.prompt.build_audio_turn_open_ids(evt_id)
        self.engine.open_audio_span(open_ids)
        self._kv_tokens.extend(open_ids)
        self._audio_pos = self.engine.checkpoint()

    def _push_frames(self, frames: Sequence[np.ndarray]) -> int:
        if not frames:
            return 0
        pcm = np.concatenate(frames)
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
        return pushed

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
        if not any(id(t) in self._history_audio_frames for t in self.history):
            prefix = self.prompt.build_prefix_ids(self.system_text, self.history, max_span=self._max_audio_span())
            return self._sync_prefix(prefix)

        max_span = self._max_audio_span()
        # Build flat list of expected items: either `int` token or `("audio_frames", list[np.ndarray])`.
        sys_ids = self.prompt.build_prefix_ids(self.system_text, [], max_span=max_span)
        segments: list[tuple[str, Any]] = [("tokens", sys_ids)]
        for turn in self.history:
            frames = self._history_audio_frames.get(id(turn))
            if turn.user_text is None and frames is not None:
                open_ids = self.prompt.build_audio_turn_open_ids(turn.evt_id)
                segments.append(("tokens", open_ids[:-1]))  # `<|turn>user\n<EVT>\n`
                segments.append(("audio", (turn.evt_id, frames)))
                segments.append(("tokens", [EOA_ID, TURN_END, *self.prompt.nl_ids]))
            else:
                turn_prefix = self.prompt.build_prefix_ids("", [turn], max_span=max_span)
                # Strip system header `[BOS, TURN_START, system\n, TURN_END, \n]`
                sys_empty_len = len(self.prompt.build_prefix_ids("", [], max_span=max_span))
                user_and_model = turn_prefix[sys_empty_len:]
                segments.append(("tokens", user_and_model))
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
            else:
                _evt_id, frames = payload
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
                        if not (isinstance(cur, tuple) and cur[0] == "audio" and cur[2] == idx):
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
            else:
                _evt_id, frames = payload
                self._span_seq += 1
                self._current_span_id = self._span_seq
                self._span_audio_total = 0
                self._active_span_tokens = 0
                self.engine.open_audio_span([BOA_ID])
                self._kv_tokens.append(BOA_ID)
                self._push_frames(frames)
                self.engine.close_audio_span((), compute_last_logits=False)
            seg_idx += 1
        return kv_pos

    def _trim_history_if_needed(self) -> None:
        while self.engine.cur_pos > self.cfg.ctx_soft_limit and len(self.history) > 2:
            dropped = self.history.pop(0)
            self._history_audio_frames.pop(id(dropped), None)
            self._sync_history_prefix()

    def start(self) -> None:
        """Reset KV cache, decode system + history prefix, and open initial listening span."""
        self.engine.reset()
        self._kv_tokens.clear()
        self._history_audio_frames.clear()
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames.clear()
        self._playing_frames.clear()
        self.playing = False
        self.speech_seen_in_span = False
        self.post_speech_idle_ticks = 0
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._yield_streak = 0
        self.speech_seen_in_playing_span = False
        self.playing_speech_onset_idx = None
        self._yield_followup_pending = False
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._yield_streak = 0

        prefix = self.prompt.build_prefix_ids(self.system_text, self.history, max_span=self._max_audio_span())
        self._decode_tokens(prefix, compute_last_logits=False)
        self._turn_start = self.engine.checkpoint()
        self._open_span(EVT_LISTENING)

    def _open_new_turn(self, evt_id: int) -> None:
        self._trim_history_if_needed()
        self._sync_history_prefix()
        self._turn_start = self.engine.checkpoint()
        self._open_span(evt_id)

    def _drop_idle_span(self, evt_id: int) -> None:
        """Rewind an empty idle span while keeping the last 480 ms comfort/speech lead-in."""
        keep = self._listening_frames[-self.cfg.idle_lookback_frames :] if self.cfg.idle_lookback_frames > 0 else []
        self._rollback(self._turn_start)
        self._open_span(evt_id)
        if keep:
            self._push_frames(keep)
        self._listening_frames = list(keep)

    def _probe_current_span(
        self,
        allowed: Sequence[int],
        force_decision: int | None = None,
        auto: bool = True,
    ) -> tuple[int, int, dict[int, float]]:
        saved_audio_tokens = self.engine.audio_span_tokens
        tail = self.prompt.build_probe_tail_ids()
        self._close_span_with_tail(tail, compute_last_logits=True)
        logits = self.engine.get_last_logits()
        raw_dec = pick_decision(logits, allowed, self.cfg.decision_bias)
        default_dec = raw_dec if auto else ACT_LISTEN
        dec = int(force_decision) if force_decision is not None else default_dec
        summary = _extract_logits_summary(logits, allowed)
        self._last_saved_audio_tokens = saved_audio_tokens
        return dec, raw_dec, summary

    def step_audio(
        self,
        pcm_chunk: np.ndarray,
        force_decision: int | None = None,
        auto: bool = True,
    ) -> ProbeResult | None:
        """Append 16 kHz PCM into the active audio span and evaluate turn-taking FSM rules."""
        if not self.engine.in_audio_span:
            raise RuntimeError("Audio span is closed; open a turn before stepping audio")
        frames, self._pending_pcm = _to_floor_frames(pcm_chunk, self._pending_pcm, self._rng)
        if not frames:
            return None

        evt_id = EVT_PLAYING if self.playing else EVT_LISTENING
        if self.playing:
            pre_len = len(self._playing_frames)
            self._playing_frames.extend(frames)
            allowed = PLAYING_ALLOWED
        else:
            pre_len = len(self._listening_frames)
            self._listening_frames.extend(frames)
            allowed = YIELD_FOLLOWUP_ALLOWED if self._yield_followup_pending else USER_TURN_ALLOWED

        self._push_frames(frames)
        dec, raw_dec, summary = self._probe_current_span(allowed, force_decision=force_decision, auto=auto)
        audio_tokens = self._span_audio_total
        self._yield_followup_pending = False

        if self.playing:
            if dec == ACT_LISTEN:
                self._yield_streak = 0
                self.speech_seen_in_playing_span = True
                if self.playing_speech_onset_idx is None:
                    self.playing_speech_onset_idx = pre_len
                self._rollback(self._audio_pos)
                self.engine.in_audio_span = True
                self.engine.audio_span_tokens = self._last_saved_audio_tokens
            elif dec == ACT_IDLE:
                self._yield_streak = 0
                self._rollback(self._audio_pos)
                self.engine.in_audio_span = True
                self.engine.audio_span_tokens = self._last_saved_audio_tokens
            elif dec == ACT_YIELD:
                self._yield_streak += 1
                self.speech_seen_in_playing_span = True
                if self.playing_speech_onset_idx is None:
                    self.playing_speech_onset_idx = pre_len
                if self._yield_streak < max(1, int(self.cfg.yield_confirm_ticks)):
                    self._rollback(self._audio_pos)
                    self.engine.in_audio_span = True
                    self.engine.audio_span_tokens = self._last_saved_audio_tokens
                    return ProbeResult(ACT_LISTEN, raw_dec, summary, audio_tokens_in_turn=audio_tokens)
                self._yield_streak = 0
            return ProbeResult(dec, raw_dec, summary, audio_tokens_in_turn=audio_tokens)

        # EVT_LISTENING state machine
        if dec == ACT_LISTEN:
            self._speak_streak = 0
            self._listen_onset_streak += 1
            if self._listen_onset_streak >= max(1, int(self.cfg.speech_onset_confirm_ticks)):
                self.speech_seen_in_span = True
            self.post_speech_idle_ticks = 0
            self._rollback(self._audio_pos)
            self.engine.in_audio_span = True
            self.engine.audio_span_tokens = self._last_saved_audio_tokens
            return ProbeResult(dec, raw_dec, summary, audio_tokens_in_turn=audio_tokens)

        if dec == ACT_IDLE:
            self._speak_streak = 0
            self._listen_onset_streak = 0
            if not self.speech_seen_in_span:
                self._drop_idle_span(evt_id)
                return ProbeResult(dec, raw_dec, summary, dropped_idle=True, audio_tokens_in_turn=self._span_audio_total)

            # P0-4: never drop user speech already heard in this span.
            self.post_speech_idle_ticks += 1
            if self.post_speech_idle_ticks >= self.cfg.post_speech_idle_fallback_ticks:
                self.post_speech_idle_ticks = 0
                return ProbeResult(
                    ACT_SPEAK,
                    raw_dec,
                    summary,
                    dropped_idle=False,
                    fallback_speak=True,
                    audio_tokens_in_turn=audio_tokens,
                )
            self._rollback(self._audio_pos)
            self.engine.in_audio_span = True
            self.engine.audio_span_tokens = self._last_saved_audio_tokens
            return ProbeResult(ACT_LISTEN, raw_dec, summary, dropped_idle=False, audio_tokens_in_turn=audio_tokens)

        # ACT_SPEAK: require consecutive ticks if speak_confirm_ticks > 1; otherwise leave probe tail in KV.
        self._listen_onset_streak = 0
        self._speak_streak += 1
        if self._speak_streak < max(1, int(self.cfg.speak_confirm_ticks)):
            self.post_speech_idle_ticks = 0
            self._rollback(self._audio_pos)
            self.engine.in_audio_span = True
            self.engine.audio_span_tokens = self._last_saved_audio_tokens
            return ProbeResult(ACT_LISTEN, raw_dec, summary, audio_tokens_in_turn=audio_tokens)
        self._speak_streak = 0
        self.post_speech_idle_ticks = 0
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

        self._span_seq += 1
        self._current_span_id = self._span_seq
        self._span_audio_total = 0
        self._active_span_tokens = 0
        self.engine.open_audio_span(open_ids)
        self._kv_tokens.extend(open_ids)
        self._push_frames(self._playing_frames)
        self._close_span_with_tail(self.prompt.build_probe_tail_ids(), compute_last_logits=True)

        dec = pick_decision(self.engine.get_last_logits(), PLAYING_ALLOWED, self.cfg.decision_bias)
        self._rollback(gen_pos)
        self._current_span_id = saved_span_id
        self._span_audio_total = saved_audio_total
        self._active_span_tokens = saved_active_tokens

        if dec == ACT_YIELD:
            self.speech_seen_in_playing_span = True
            if self.playing_speech_onset_idx is None:
                self.playing_speech_onset_idx = pre_len
            onset = max(0, (self.playing_speech_onset_idx or 0) - self.cfg.playing_carryover_preroll_frames)
            carry = np.concatenate(self._playing_frames[onset:]) if self._playing_frames[onset:] else None
            return True, carry

        if dec == ACT_LISTEN:
            self.speech_seen_in_playing_span = True
            if self.playing_speech_onset_idx is None:
                self.playing_speech_onset_idx = pre_len
        return False, None

    def _generate_tokens_loop(
        self,
        on_clause: Callable[[str], None] | None = None,
        pop_incoming_pcm: Callable[[], np.ndarray | None] | None = None,
    ) -> GenerateResult:
        gen_tokens: list[int] = []
        clause_buf = ""
        full_pieces: list[str] = []
        first_clause_sent = False
        pending_gen_pcm = np.zeros(0, dtype=np.float32)
        unprobed_frames: list[np.ndarray] = []
        cur_logits: np.ndarray | None = None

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
            tok = sample_next_token(
                logits,
                forbidden_ids=self.forbidden_ids,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                recent_token_ids=gen_tokens,
                repeat_penalty=self.cfg.repeat_penalty,
                repeat_last_n=self.cfg.repeat_last_n,
                rng=self._rng,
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
                    new_f, pending_gen_pcm = _to_floor_frames(raw_pcm, pending_gen_pcm, self._rng)
                    if new_f:
                        pre_len = len(self._playing_frames)
                        self._playing_frames.extend(new_f)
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
    ) -> GenerateResult:
        """Decode `ACT_SPEAK (12)` (P0-1) and sample reply text with optional P0-3 probes."""
        if self.engine.in_audio_span:
            raise RuntimeError("Audio span must be closed at probe tail before calling generate_reply()")
        self._playing_frames.clear()
        self.speech_seen_in_playing_span = False
        self.playing_speech_onset_idx = None
        self._decode_tokens([ACT_SPEAK], compute_last_logits=True)
        return self._generate_tokens_loop(on_clause=on_clause, pop_incoming_pcm=pop_incoming_pcm)

    def enter_playing(
        self,
        user_turn_text: str | None,
        user_audio_n_tokens: int | None,
        ai_text: str,
        initial_playing_pcm: np.ndarray | None = None,
    ) -> None:
        """Commit completed turn to history and open `EVT_PLAYING` audio monitoring."""
        turn = HistoryTurn(
            user_text=user_turn_text,
            user_audio_n_tokens=user_audio_n_tokens,
            ai_text=ai_text,
            evt_id=EVT_LISTENING,
            ai_action_id=ACT_SPEAK if user_turn_text is None else None,
        )
        self.history.append(turn)
        if user_turn_text is None and self._listening_frames:
            self._history_audio_frames[id(turn)] = [f.copy() for f in self._listening_frames]
        self.playing = True
        self.speech_seen_in_span = False
        self.post_speech_idle_ticks = 0
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._yield_streak = 0
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames.clear()
        if (
            user_turn_text is None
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
        if initial_playing_pcm is not None and initial_playing_pcm.size > 0:
            new_f, self._pending_pcm = _to_floor_frames(initial_playing_pcm, self._pending_pcm, self._rng)
            if new_f and not self._playing_frames:
                self._playing_frames.extend(new_f)
            if new_f:
                self._push_frames(new_f)

    def replace_last_user_audio_with_asr(self, asr_text: str) -> bool:
        """Substitute the latest audio-placeholder history turn with finished CPU ASR text."""
        for idx in range(len(self.history) - 1, -1, -1):
            turn = self.history[idx]
            if turn.user_text is None and turn.user_audio_n_tokens is not None:
                self._history_audio_frames.pop(id(turn), None)
                self.history[idx] = HistoryTurn(
                    user_text=asr_text,
                    user_audio_n_tokens=turn.user_audio_n_tokens,
                    ai_text=turn.ai_text,
                    evt_id=turn.evt_id,
                    ai_action_id=turn.ai_action_id,
                )
                return True
        return False

    def transition_playing_to_listening(
        self,
        spoken_prefix: str,
        triggered_by_yield: bool,
        interrupted_user_text: str | None = None,
        interrupted_user_audio_n_tokens: int | None = None,
    ) -> int:
        """Return to `EVT_LISTENING`, committing `spoken_prefix` and replaying carryover PCM."""
        unchanged_audio_history = False
        if self.playing and self.history:
            last = self.history[-1]
            unchanged_audio_history = (last.user_text is None and spoken_prefix == last.ai_text)
            updated = HistoryTurn(
                user_text=last.user_text,
                user_audio_n_tokens=last.user_audio_n_tokens,
                ai_text=spoken_prefix,
                evt_id=last.evt_id,
                ai_action_id=last.ai_action_id,
            )
            if id(last) in self._history_audio_frames:
                self._history_audio_frames[id(updated)] = self._history_audio_frames.pop(id(last))
            self.history[-1] = updated
        elif not self.playing and (interrupted_user_text is not None or interrupted_user_audio_n_tokens is not None):
            turn = HistoryTurn(
                user_text=interrupted_user_text,
                user_audio_n_tokens=interrupted_user_audio_n_tokens,
                ai_text=spoken_prefix,
                evt_id=EVT_LISTENING,
                ai_action_id=ACT_SPEAK if interrupted_user_text is None else None,
            )
            if interrupted_user_text is None and self._listening_frames:
                self._history_audio_frames[id(turn)] = [f.copy() for f in self._listening_frames]
            self.history.append(turn)
        self.playing = False
        self.speech_seen_in_span = False
        self.post_speech_idle_ticks = 0
        self._listen_onset_streak = 0
        self._speak_streak = 0
        self._yield_streak = 0
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self._listening_frames.clear()

        carry_frames: list[np.ndarray] = []
        if self.speech_seen_in_playing_span or triggered_by_yield:
            onset = self.playing_speech_onset_idx if self.playing_speech_onset_idx is not None else 0
            start_idx = max(0, onset - self.cfg.playing_carryover_preroll_frames)
            carry_frames = [f.copy() for f in self._playing_frames[start_idx:]]

        self._playing_frames.clear()
        self.speech_seen_in_playing_span = False
        self.playing_speech_onset_idx = None
        self._yield_followup_pending = bool(triggered_by_yield)
        if triggered_by_yield or carry_frames:
            self.speech_seen_in_span = True

        if unchanged_audio_history and self.engine.cur_pos <= self.cfg.ctx_soft_limit:
            self._rollback(self._turn_start)
            self._open_span(EVT_LISTENING)
        else:
            self._open_new_turn(EVT_LISTENING)
        if carry_frames:
            self._listening_frames.extend(carry_frames)
            return self._push_frames(carry_frames)
        return 0

    def generate_text_turn(
        self,
        user_text: str,
        on_clause: Callable[[str], None] | None = None,
        pop_incoming_pcm: Callable[[], np.ndarray | None] | None = None,
    ) -> GenerateResult:
        """Handle a Tofulive text prompt (comment/Thinker) safely with `parse_special=False`."""
        self._sync_history_prefix()
        self._turn_start = self.engine.checkpoint()
        open_ids = self.prompt.build_text_turn_open_ids(user_text)
        self._decode_tokens(open_ids, compute_last_logits=True)
        self._playing_frames.clear()
        self.speech_seen_in_playing_span = False
        self.playing_speech_onset_idx = None
        return self._generate_tokens_loop(on_clause=on_clause, pop_incoming_pcm=pop_incoming_pcm)
