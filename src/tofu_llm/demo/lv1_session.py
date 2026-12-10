"""Lv.1 VAD-less continuous-streaming Audio-IN -> Text-OUT session manager."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import inspect
import io
import time
from typing import Any, Awaitable, Callable, Literal
import wave

import numpy as np

from tofu_llm.data.personas import PersonaSeed
from tofu_llm.demo.session import HistoryEntry, SentenceCutter, SessionConfig, synthesize_tts_wav
from tofu_llm.demo.tools import DemoToolExecutor
from tofu_llm.protocol import (
    MODEL_THOUGHT_PREFIX,
    NO_SPEECH_ACTIONS,
    TURN_END,
    TURN_START,
    StreamResponseParser,
    Tokens,
    render_event_turn,
    render_model_turn,
    render_system_turn,
)
from tofu_llm.schema import (
    ModelAction,
    OutputSegment,
    StreamEvent,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
    VoiceInput,
)

ACTION_TO_ID: dict[str, int] = {
    "idle": 9,
    "speak": 12,
    "backchannel": 13,
    "listen": 14,
    "yield": 15,
}


def decode_audio_b64_to_16k_f32(
    audio_b64: str,
    sample_rate: int = 16000,
    is_wav: bool = False,
) -> np.ndarray:
    """Decode base64 WAV or raw PCM16LE bytes into 16kHz mono float32."""
    raw = base64.b64decode(audio_b64)
    if is_wav or raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw), "rb") as wf:
            src_sr = wf.getframerate()
            nch = wf.getnchannels()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            pcm = pcm.reshape(-1, nch).mean(axis=1)
    else:
        src_sr = sample_rate
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    if src_sr != 16000 and pcm.size > 0:
        n_out = max(1, int(round(pcm.size * 16000 / src_sr)))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
    return pcm


def _v3_stream_prefix(playing_at: str | None = None, system_event: str | None = None) -> str:
    """Build Protocol v3 `<|turn>user` prefix with text events strictly BEFORE `<|audio>`."""
    parts: list[str] = [f"{TURN_START}user\n"]
    if playing_at:
        parts.append(f"{Tokens.EVT_PLAYING}{playing_at}\n")
    if system_event:
        parts.append(f"{Tokens.EVT_SYSTEM}{system_event}\n")
    return "".join(parts)


def _clean_played_watermark(text: str) -> str:
    s = text.strip()
    if s.startswith("再生中: 「") and s.endswith("」"):
        return s[len("再生中: 「") : -1].strip()
    if s.startswith("再生中: "):
        return s[len("再生中: ") :].strip()
    return s


class Lv1DuplexSessionManager:
    """Manages a live VAD-less 2-state continuous-KV-cache duplex session."""

    def __init__(
        self,
        engine: Any,
        irodori_url: str = "http://127.0.0.1:8081",
        model_name: str = "duplex-gemma4-12b-lv1",
        tool_executor: DemoToolExecutor | None = None,
    ) -> None:
        self.engine = engine
        self.irodori_url = irodori_url.rstrip("/")
        self.model_name = model_name
        self.media_marker = getattr(engine, "media_marker", "<__media__>")
        self.config = SessionConfig()
        self.history: list[HistoryEntry] = []
        self.conversation_summary: str = ""
        self.pending_tool_responses: list[ToolResponse] = []
        self.tool_executor = tool_executor or DemoToolExecutor()

        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lv1-engine")
        self._system_prefilled: bool = False
        self._stream_event: StreamEvent | None = None
        self._active_audio_tokens: int = 0
        self._active_audio_turns: int = 0
        self._speech_cancel_event: asyncio.Event = asyncio.Event()

        # Protocol v3 2-state VAD-less continuous streaming state
        self._state: Literal["idle_listening", "playing"] = "idle_listening"
        self._span_start_pos: int | None = None
        self._span_playing_at: str | None = None
        self._last_turn_kv_start: int | None = None
        self._last_turn_tags: list[str] = []
        self._played_text_watermark: str = ""
        self._lookback_pcm: np.ndarray = np.zeros(0, dtype=np.float32)
        self._playing_bargein_pcm: list[np.ndarray] = []
        self._since_last_probe_s: float = 0.0
        self._forked_tool_tasks: list[tuple[ToolCall, asyncio.Task[ToolResponse]]] = []
        self._saved_probe_tail: np.ndarray = np.zeros(0, dtype=np.float32)
        self._saved_probe_span_toks: int = 0

    def cancel_active_speech(self) -> None:
        """Immediately cancel any in-flight streaming TTS clauses (e.g. on ACT_YIELD barge-in)."""
        self._speech_cancel_event.set()

    def set_played_watermark(self, played_text: str) -> None:
        """Update the text prefix confirmed to have played to the listener."""
        self._played_text_watermark = _clean_played_watermark(played_text)

    def close(self) -> None:
        self._executor.shutdown(wait=False)

    async def _run_sync(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def _reset_sync(self) -> None:
        self.engine.reset()
        self._system_prefilled = False
        self._stream_event = None
        self._active_audio_tokens = 0
        self._active_audio_turns = 0
        self._state = "idle_listening"
        self._span_start_pos = None
        self._span_playing_at = None
        self._last_turn_kv_start = None
        self._last_turn_tags = []
        self._played_text_watermark = ""
        self._lookback_pcm = np.zeros(0, dtype=np.float32)
        self._playing_bargein_pcm.clear()
        self._since_last_probe_s = 0.0
        for _, task in self._forked_tool_tasks:
            task.cancel()
        self._forked_tool_tasks.clear()
        self._saved_probe_tail = np.zeros(0, dtype=np.float32)
        self._saved_probe_span_toks = 0

    def reset(self) -> None:
        self.history.clear()
        self.conversation_summary = ""
        self.pending_tool_responses.clear()
        self.tool_executor.reset()
        self._reset_sync()

    def apply_persona(self, persona: PersonaSeed, tools: list[ToolDeclaration] | None = None) -> None:
        self.config.persona_id = persona.persona_id
        self.config.persona_prompt = persona.prompt
        self.config.available_tags = list(persona.tags)
        if tools is not None:
            self.config.available_tools = list(tools)
        self._reset_sync()

    def _ensure_system_prefilled_sync(self) -> None:
        if self._system_prefilled:
            return
        persona_with_summary = self.config.persona_prompt
        if self.conversation_summary.strip():
            persona_with_summary = (
                f"{persona_with_summary}\n\n"
                f"【これまでの会話メモ（参考。常に最新の相手音声を最優先すること）】\n"
                f"{self.conversation_summary.strip()}"
            )
        sys_turn = render_system_turn(
            persona_with_summary,
            self.config.available_tags,
            self.config.available_tools,
        )
        self.engine.decode_text(sys_turn, add_special=True, parse_special=True, compute_last_logits=False)
        self._system_prefilled = True

    def _build_logit_bias(self, playing_at: str | None) -> dict[int, float] | None:
        """Enforce 2-state action constraints via hard logit masking."""
        biases: dict[int, float] = {}
        explicit: set[str] = set()
        for action_name, bias_val in self.config.logit_bias.items():
            if abs(float(bias_val)) > 1e-6 and action_name in ACTION_TO_ID:
                biases[ACTION_TO_ID[action_name]] = float(bias_val)
                explicit.add(action_name)

        if playing_at is None:
            # STATE_IDLE_LISTENING: forbid ACT_YIELD
            if "yield" not in explicit:
                biases[ACTION_TO_ID["yield"]] = -100.0
        else:
            # STATE_PLAYING: forbid ACT_SPEAK and ACT_BACKCHANNEL to prevent self-interruption loops
            if "speak" not in explicit:
                biases[ACTION_TO_ID["speak"]] = -100.0
            if "backchannel" not in explicit:
                biases[ACTION_TO_ID["backchannel"]] = -100.0

        return biases or None

    # ------------------------------------------------------------------
    # True VAD-less Continuous Streaming Loop (Protocol v3)
    # ------------------------------------------------------------------

    async def feed_continuous_pcm(
        self,
        pcm_f32: np.ndarray,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        playing_at: str | None = None,
        speaker: str = "ゲスト",
        system_event: str | None = None,
    ) -> dict[str, Any]:
        """Unconditionally stream 16kHz float32 PCM into KV cache and probe periodically.

        Contains zero RMS / VAD thresholds: silence, ambient noise, and speech flow identically
        into the open `<|audio>` span until the model emits `ACT_IDLE`, `ACT_LISTEN`,
        `ACT_BACKCHANNEL`, `ACT_SPEAK`, or `ACT_YIELD`.
        """
        pcm = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        is_playing = playing_at is not None
        if is_playing and playing_at:
            self.set_played_watermark(playing_at)

        async with self._lock:
            lookback_cap = max(640, int(round(16000 * self.config.lookback_seconds)))
            if pcm.size > 0:
                combined = np.concatenate([self._lookback_pcm, pcm]) if self._lookback_pcm.size else pcm
                self._lookback_pcm = combined[-lookback_cap:].copy()

            def _push_chunk_sync() -> tuple[int, int, bool]:
                self._ensure_system_prefilled_sync()

                if self._state == "playing" and not is_playing:
                    # Playback completed naturally without barge-in -> discard temporary STATE_PLAYING span
                    if self.engine.in_audio_span and self._span_start_pos is not None:
                        if hasattr(self.engine, "reset_audio_span_with_lookback"):
                            self.engine.reset_audio_span_with_lookback(
                                self._span_start_pos,
                                _v3_stream_prefix(system_event=system_event),
                                self._lookback_pcm,
                            )
                        else:
                            self.engine.rollback_to_audio_span(self._span_start_pos)
                    self._state = "idle_listening"
                    self._span_playing_at = None
                    self._playing_bargein_pcm.clear()
                    self._played_text_watermark = ""
                elif self._state == "idle_listening" and is_playing:
                    if self.engine.in_audio_span and self._span_start_pos is not None:
                        self.engine.rollback(self._span_start_pos)
                        self.engine.in_audio_span = False
                    self._state = "playing"
                    self._playing_bargein_pcm.clear()

                if not self.engine.in_audio_span:
                    if not is_playing and self.pending_tool_responses:
                        tr_ev = StreamEvent(tool_responses=list(self.pending_tool_responses))
                        self.pending_tool_responses.clear()
                        self.engine.decode_text(
                            render_event_turn(tr_ev, use_audio=False),
                            add_special=False,
                            parse_special=True,
                        )
                    self._span_start_pos = int(self.engine.cur_pos)
                    self._span_playing_at = playing_at if is_playing else None
                    self.engine.begin_audio_span(
                        _v3_stream_prefix(playing_at=self._span_playing_at, system_event=system_event)
                    )

                n_toks = 0
                if pcm.size > 0:
                    n_toks = int(self.engine.push_audio_pcm(pcm, flush_pad=False))
                    self._active_audio_tokens += n_toks
                    if is_playing:
                        self._playing_bargein_pcm.append(pcm.copy())
                    if hasattr(self.engine, "split_audio_span_if_needed"):
                        self.engine.split_audio_span_if_needed()

                self._since_last_probe_s += float(pcm.size) / 16000.0
                should_probe = self._since_last_probe_s >= float(self.config.probe_interval_s)
                return n_toks, int(self.engine.cur_pos), should_probe

            n_toks, kv_pos, should_probe = await self._run_sync(_push_chunk_sync)
            if not should_probe:
                return {
                    "type": "audio_chunk_ack",
                    "audio_tokens": n_toks,
                    "kv_pos": kv_pos,
                    "probed": False,
                }

            self._since_last_probe_s = 0.0
            result, post_tool_resps = await self._run_continuous_probe_locked(
                emit=emit,
                playing_at=playing_at,
                speaker=speaker,
            )

        if post_tool_resps:
            await self.handle_event(StreamEvent(tool_responses=post_tool_resps), emit=emit, _depth=1)
        return result

    async def _run_continuous_probe_locked(
        self,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        playing_at: str | None,
        speaker: str,
    ) -> tuple[dict[str, Any], list[ToolResponse]]:
        is_playing = playing_at is not None
        logit_bias = self._build_logit_bias(playing_at)

        def _prepare_probe_sync() -> tuple[int, int]:
            cp_span_end = int(self.engine.checkpoint())
            saved_tail = getattr(self.engine, "_pcm_tail", np.zeros(0, dtype=np.float32)).copy()
            saved_span_toks = int(getattr(self.engine, "audio_span_tokens", 0))
            self._saved_probe_tail = saved_tail
            self._saved_probe_span_toks = saved_span_toks
            self.engine._pcm_tail = np.zeros(0, dtype=np.float32)
            self.engine.end_audio_span(f"{TURN_END}\n", compute_last_logits=False)
            cp_after_audio_end = int(self.engine.checkpoint())
            self.engine.decode_text(
                MODEL_THOUGHT_PREFIX,
                add_special=False,
                parse_special=True,
                compute_last_logits=True,
            )
            return cp_span_end, cp_after_audio_end

        cp_span_end, cp_after_audio_end = await self._run_sync(_prepare_probe_sync)
        t0 = time.perf_counter()
        parser = StreamResponseParser()
        first_token_ms: float | None = None
        decision_ms: float | None = None
        first_audio_ms: float | None = None
        raw_parts: list[str] = []

        stream_tts = bool(
            self.config.stream_tts_clauses
            and self.config.tts_backend not in {"off", "browser"}
        )
        cutter = (
            SentenceCutter(max_clause_chars=self.config.max_clause_chars)
            if stream_tts
            else None
        )
        cancel_ev = asyncio.Event()
        self._speech_cancel_event = cancel_ev
        tts_queue: asyncio.Queue[tuple[int, str, str, list[str]] | None] = asyncio.Queue()
        seen_action: str | None = None
        seen_tags: list[str] = []
        clause_idx = 0
        emitted_tts_clauses = 0

        async def _tts_worker() -> None:
            nonlocal first_audio_ms, emitted_tts_clauses
            while True:
                item = await tts_queue.get()
                if item is None:
                    break
                if cancel_ev.is_set():
                    continue
                c_idx, c_text, c_action, c_tags = item
                t_c0 = time.perf_counter()
                try:
                    wav_bytes = await synthesize_tts_wav(
                        text=c_text,
                        tags=c_tags,
                        backend=self.config.tts_backend,
                        irodori_url=self.irodori_url,
                        edge_voice=self.config.edge_voice,
                        speed=self.config.tts_speed,
                        seed=self.config.tts_seed,
                    )
                except Exception as exc:
                    await emit({"type": "protocol_warning", "message": f"Streaming TTS clause {c_idx} error: {exc}"})
                    continue
                if cancel_ev.is_set() or not wav_bytes:
                    continue
                tts_ms = (time.perf_counter() - t_c0) * 1000.0
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - t0) * 1000.0
                emitted_tts_clauses += 1
                await emit(
                    {
                        "type": "tts_audio",
                        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        "text": c_text,
                        "clause_index": c_idx,
                        "is_streaming_clause": True,
                        "tts_ms": round(tts_ms, 1),
                        "first_audio_ms": round(first_audio_ms, 1),
                        "action": c_action,
                        "tags": c_tags,
                    }
                )

        tts_worker_task = asyncio.create_task(_tts_worker()) if stream_tts else None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _producer() -> None:
            local_parser = StreamResponseParser()
            early_stop_action: str | None = None
            forked_commit = False
            try:
                for _, piece in self.engine.generate_stream(
                    max_new_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    logit_bias=logit_bias,
                    repeat_penalty=self.config.repeat_penalty,
                    repeat_last_n=self.config.repeat_last_n,
                    stop_on_repetition=self.config.stop_on_repetition,
                    thought_budget_cap=self.config.thought_budget_cap,
                ):
                    loop.call_soon_threadsafe(q.put_nowait, ("piece", piece))
                    for pev in local_parser.push(piece):
                        if pev.kind == "decision":
                            act = str(pev.value)
                            if act in {"idle", "yield"}:
                                early_stop_action = act
                                break
                            if act == "speak" and self._forked_tool_tasks:
                                forked_commit = True
                                break
                    if early_stop_action is not None or forked_commit:
                        break

                if forked_commit:
                    loop.call_soon_threadsafe(q.put_nowait, ("forked_tool_commit", None))
                    return
                if early_stop_action is not None:
                    loop.call_soon_threadsafe(q.put_nowait, ("early_stop", early_stop_action))
                    return

                local_parser.flush()
                if local_parser.action in {"speak", "backchannel"}:
                    self.engine.decode_text(f"{TURN_END}\n", add_special=False, parse_special=True)
                loop.call_soon_threadsafe(q.put_nowait, ("done", local_parser.action))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("error", exc))

        fut = loop.run_in_executor(self._executor, _producer)
        early_stop_action: str | None = None
        forked_commit = False
        try:
            while True:
                kind, val = await q.get()
                if kind == "done":
                    break
                if kind == "early_stop":
                    early_stop_action = str(val)
                    break
                if kind == "forked_tool_commit":
                    forked_commit = True
                    break
                if kind == "error":
                    cancel_ev.set()
                    await emit({"type": "error", "message": f"lv1 probe error: {val}"})
                    break
                piece = str(val)
                if not piece:
                    continue
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000.0
                raw_parts.append(piece)
                for pev in parser.push(piece):
                    if pev.kind == "decision":
                        seen_action = str(pev.value)
                        decision_ms = (time.perf_counter() - t0) * 1000.0
                        if seen_action in {"speak", "backchannel"} and not self._forked_tool_tasks:
                            await emit(
                                {
                                    "type": "turn_start",
                                    "backend": "lv1",
                                    "kv_pos": int(self.engine.cur_pos),
                                    "has_audio": True,
                                    "playing_at": playing_at,
                                }
                            )
                            await emit(
                                {
                                    "type": "decision",
                                    "action": seen_action,
                                    "ttft_ms": round(first_token_ms or decision_ms, 1),
                                    "decision_ms": round(decision_ms, 1),
                                }
                            )
                    elif pev.kind == "thought" and seen_action in {"speak", "backchannel", None}:
                        pass
                    elif pev.kind == "tag" and seen_action in {"speak", "backchannel"}:
                        seen_tags.append(str(pev.value))
                        await emit({"type": "tag", "value": pev.value})
                    elif pev.kind == "text" and seen_action in {"speak", "backchannel"} and not self._forked_tool_tasks:
                        await emit({"type": "text_delta", "text": pev.value})
                        if cutter is not None:
                            for clause in cutter.push(str(pev.value)):
                                tts_queue.put_nowait((clause_idx, clause, seen_action, list(seen_tags)))
                                clause_idx += 1
                    elif pev.kind == "tool_call" and seen_action == "speak" and not self._forked_tool_tasks:
                        await emit(
                            {
                                "type": "tool_call",
                                "name": pev.value.name,
                                "arguments": pev.value.arguments,
                            }
                        )
        finally:
            await fut
            if forked_commit:
                cancel_ev.set()
            elif cutter is not None and not cancel_ev.is_set() and seen_action in {"speak", "backchannel"}:
                for clause in cutter.flush():
                    tts_queue.put_nowait((clause_idx, clause, seen_action, list(seen_tags)))
                    clause_idx += 1
            if tts_worker_task is not None:
                tts_queue.put_nowait(None)
                await tts_worker_task

        parser.flush()
        probe_ms = (time.perf_counter() - t0) * 1000.0
        action = parser.to_model_action()
        act_name = early_stop_action or (action.action if action else "listen")

        # Handle Forked-Slot 2-phase commit when ACT_SPEAK follows speculative ACT_LISTEN tool calls
        if forked_commit:
            tcs: list[ToolCall] = []
            trs: list[ToolResponse] = []
            for tc, task in self._forked_tool_tasks:
                tcs.append(tc)
                trs.append(await task)
            self._forked_tool_tasks.clear()

            def _commit_forked_tools_sync() -> int:
                self.engine.rollback(cp_after_audio_end)
                listen_turn = render_model_turn(ModelAction(action="listen", tool_calls=tcs))
                tr_ev = StreamEvent(tool_responses=trs)
                tr_turn = render_event_turn(tr_ev, use_audio=False)
                self.engine.decode_text(f"{listen_turn}{tr_turn}", add_special=False, parse_special=True)
                new_kv_start = int(self.engine.checkpoint())
                self.engine.decode_text(
                    MODEL_THOUGHT_PREFIX,
                    add_special=False,
                    parse_special=True,
                    compute_last_logits=True,
                )
                self.engine.in_audio_span = False
                return new_kv_start

            new_kv_start = await self._run_sync(_commit_forked_tools_sync)
            self.history.append(
                HistoryEntry(
                    event=StreamEvent(voice=VoiceInput(speaker=speaker, text="", audio_path="__live_stream__.wav")),
                    action=ModelAction(action="listen", tool_calls=tcs),
                )
            )
            tr_event = StreamEvent(tool_responses=trs)
            speak_action, speak_tool_resps = await self._stream_generate_and_finalize(
                tr_event,
                emit,
                has_audio=True,
                kv_turn_start=new_kv_start,
            )
            self._active_audio_turns += 1
            self._span_start_pos = None
            self._span_playing_at = None
            return {
                "type": "probe_result",
                "action": speak_action.action if speak_action else "speak",
                "plain_text": speak_action.plain_text if speak_action else "",
                "rolled_back": False,
                "forked_tool_commit": True,
                "probe_ms": round(probe_ms, 1),
            }, speak_tool_resps

        # 1) ACT_IDLE: roll back probe or evict full idle span with 0.4s lookback
        if act_name == "idle":
            def _handle_idle_sync() -> tuple[bool, float, int]:
                t_rb0 = time.perf_counter()
                evict_thresh = int(25 * float(self.config.idle_evict_seconds))
                if self._saved_probe_span_toks >= evict_thresh and self._span_start_pos is not None:
                    if hasattr(self.engine, "reset_audio_span_with_lookback"):
                        self.engine.reset_audio_span_with_lookback(
                            self._span_start_pos,
                            _v3_stream_prefix(playing_at=self._span_playing_at),
                            self._lookback_pcm,
                        )
                    else:
                        self.engine.rollback_to_audio_span(self._span_start_pos)
                    if is_playing:
                        self._playing_bargein_pcm = (
                            [self._lookback_pcm.copy()] if self._lookback_pcm.size else []
                        )
                    evicted = True
                else:
                    self.engine.rollback_to_audio_span(cp_span_end)
                    self.engine._pcm_tail = self._saved_probe_tail
                    self.engine.audio_span_tokens = self._saved_probe_span_toks
                    evicted = False
                return evicted, (time.perf_counter() - t_rb0) * 1000.0, int(self.engine.cur_pos)

            evicted, rb_ms, kv_pos_after = await self._run_sync(_handle_idle_sync)
            payload = {
                "type": "probe_result",
                "action": "idle",
                "thought": "",
                "rolled_back": True,
                "evicted": evicted,
                "probe_ms": round(probe_ms, 1),
                "rollback_ms": round(rb_ms, 3),
                "kv_pos": kv_pos_after,
            }
            await emit(payload)
            return payload, []

        # 2) ACT_LISTEN: launch speculative Forked-Slot tools if any, then roll back probe
        if act_name == "listen":
            spec_tools: list[str] = []
            if action and action.tool_calls:
                for tc in action.tool_calls:
                    spec_tools.append(tc.name)
                    task = asyncio.create_task(self.tool_executor.execute(tc))
                    self._forked_tool_tasks.append((tc, task))

            def _handle_listen_sync() -> tuple[float, int]:
                t_rb0 = time.perf_counter()
                self.engine.rollback_to_audio_span(cp_span_end)
                self.engine._pcm_tail = self._saved_probe_tail
                self.engine.audio_span_tokens = self._saved_probe_span_toks
                return (time.perf_counter() - t_rb0) * 1000.0, int(self.engine.cur_pos)

            rb_ms, kv_pos_after = await self._run_sync(_handle_listen_sync)
            payload = {
                "type": "probe_result",
                "action": "listen",
                "thought": action.thought if action else "",
                "rolled_back": True,
                "speculative_tools": spec_tools,
                "probe_ms": round(probe_ms, 1),
                "rollback_ms": round(rb_ms, 3),
                "kv_pos": kv_pos_after,
            }
            await emit(payload)
            return payload, []

        # 3) ACT_YIELD: cancel active TTS, rewind KV watermark + re-feed interrupting PCM
        if act_name == "yield":
            self.cancel_active_speech()
            played = _clean_played_watermark(self._played_text_watermark or playing_at or "")

            def _handle_yield_sync() -> tuple[int, int]:
                bargein_pcm = (
                    np.concatenate(self._playing_bargein_pcm)
                    if self._playing_bargein_pcm
                    else np.zeros(0, dtype=np.float32)
                )
                if self._last_turn_kv_start is not None:
                    segs = [OutputSegment(kind="tag", value=t) for t in self._last_turn_tags]
                    trunc_val = f"{played}……" if played else "……"
                    segs.append(OutputSegment(kind="text", value=trunc_val))
                    rewound_act = ModelAction(action="speak", thought="", segments=segs)
                    rewound_turn = render_model_turn(rewound_act)
                    if hasattr(self.engine, "rewind_and_recommit_turn"):
                        self.engine.rewind_and_recommit_turn(self._last_turn_kv_start, rewound_turn)
                    else:
                        self.engine.rollback(self._last_turn_kv_start)
                        self.engine.in_audio_span = False
                        self.engine.decode_text(rewound_turn, add_special=False, parse_special=True)
                    if self.history and self.history[-1].action.action == "speak":
                        self.history[-1] = HistoryEntry(
                            event=self.history[-1].event,
                            action=rewound_act,
                            audio_b64=self.history[-1].audio_b64,
                        )
                else:
                    self.engine.rollback(cp_span_end)
                    self.engine.decode_text(f"{TURN_END}\n", add_special=False, parse_special=True)
                    self.engine.in_audio_span = False

                self._playing_bargein_pcm.clear()
                self._played_text_watermark = ""
                self._last_turn_kv_start = None
                self._last_turn_tags = []
                self._state = "idle_listening"
                self._span_playing_at = None
                self._span_start_pos = int(self.engine.cur_pos)
                self.engine.begin_audio_span(_v3_stream_prefix())
                if bargein_pcm.size > 0:
                    self.engine.push_audio_pcm(bargein_pcm, flush_pad=False)
                if self._saved_probe_tail.size > 0:
                    self.engine.push_audio_pcm(self._saved_probe_tail, flush_pad=False)
                return int(bargein_pcm.size), int(self.engine.cur_pos)

            reinjected_samples, kv_pos_after = await self._run_sync(_handle_yield_sync)
            yield_ev = {
                "type": "barge_in_yield",
                "played_watermark": played,
                "reinjected_samples": reinjected_samples,
                "kv_pos": kv_pos_after,
            }
            await emit(yield_ev)
            return {
                "type": "probe_result",
                "action": "yield",
                "played_watermark": played,
                "reinjected_samples": reinjected_samples,
                "rolled_back": False,
                "probe_ms": round(probe_ms, 1),
                "kv_pos": kv_pos_after,
            }, []

        # 4) ACT_SPEAK / ACT_BACKCHANNEL: commit streamed response directly from live KV
        def _mark_committed_sync() -> None:
            self.engine.in_audio_span = False

        await self._run_sync(_mark_committed_sync)
        self._active_audio_turns += 1
        self._span_start_pos = None
        self._span_playing_at = None

        ev = StreamEvent(
            playing_at=playing_at,
            voice=VoiceInput(speaker=speaker, text="", audio_path="__live_stream__.wav"),
        )
        tool_resps = await self._finalize_action(
            event=ev,
            action=action,
            raw="".join(raw_parts),
            emit=emit,
            t_start_ms=probe_ms,
            first_token_ms=first_token_ms or probe_ms,
            decision_ms=decision_ms or probe_ms,
            tts_already_streamed=emitted_tts_clauses > 0,
            first_audio_ms=first_audio_ms,
            kv_turn_start=cp_after_audio_end if action and action.action == "speak" else None,
        )
        post_tools = tool_resps if (action is not None and action.action == "speak" and tool_resps) else []
        return {
            "type": "probe_result",
            "action": act_name,
            "thought": action.thought if action else "",
            "plain_text": action.plain_text if action else "",
            "rolled_back": False,
            "probe_ms": round(probe_ms, 1),
            "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
        }, post_tools

    # ------------------------------------------------------------------
    # Explicit Stream & Event API (WebSocket Demo / Evaluation Compat)
    # ------------------------------------------------------------------

    async def start_audio_stream(
        self,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        status: str | None = None,
        speaker: str = "ゲスト",
        playing_at: str | None = None,
        system_event: str | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            def _open() -> int:
                self._ensure_system_prefilled_sync()
                if self.engine.in_audio_span:
                    self.engine.end_audio_span(f"{TURN_END}\n", compute_last_logits=False)
                prefix = _v3_stream_prefix(playing_at=playing_at, system_event=system_event)
                if self.pending_tool_responses:
                    tr_ev = StreamEvent(tool_responses=list(self.pending_tool_responses))
                    self.pending_tool_responses.clear()
                    tr_text = render_event_turn(tr_ev, use_audio=False)
                    self.engine.decode_text(tr_text, add_special=False, parse_special=True)
                self._span_start_pos = int(self.engine.cur_pos)
                self._span_playing_at = playing_at
                self._state = "playing" if playing_at is not None else "idle_listening"
                self.engine.begin_audio_span(prefix)
                return int(self.engine.cur_pos)

            kv_pos = await self._run_sync(_open)
            self._stream_event = StreamEvent(
                playing_at=playing_at,
                system_event=system_event,
                voice=VoiceInput(status=status, speaker=speaker, text="", audio_path="__live_stream__.wav"),  # type: ignore[arg-type]
            )
            info = {"type": "audio_stream_started", "status": status, "kv_pos": kv_pos}
            await emit(info)
            return info

    async def push_audio_chunk(
        self,
        audio_b64: str,
        sample_rate: int = 16000,
        is_wav: bool = False,
    ) -> dict[str, Any]:
        pcm = decode_audio_b64_to_16k_f32(audio_b64, sample_rate=sample_rate, is_wav=is_wav)
        async with self._lock:
            def _push() -> tuple[int, int, float]:
                t0 = time.perf_counter()
                n_toks = self.engine.push_audio_pcm(pcm, flush_pad=False)
                self._active_audio_tokens += int(n_toks)
                if hasattr(self.engine, "split_audio_span_if_needed"):
                    self.engine.split_audio_span_if_needed()
                return n_toks, int(self.engine.cur_pos), (time.perf_counter() - t0) * 1000.0

            n_toks, kv_pos, chunk_ms = await self._run_sync(_push)
            return {"audio_tokens": n_toks, "kv_pos": kv_pos, "chunk_ms": round(chunk_ms, 1)}

    async def probe_audio_stream(
        self,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        max_tokens: int = 48,
    ) -> dict[str, Any]:
        """Run a mid-utterance speculative probe; rollback KV if `listen`/`idle`, or commit."""
        async with self._lock:
            playing_at = self._stream_event.playing_at if self._stream_event else self._span_playing_at
            logit_bias = self._build_logit_bias(playing_at)

            def _probe() -> tuple[str, int, float]:
                t0 = time.perf_counter()
                sig = inspect.signature(self.engine.speculative_probe).parameters
                kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
                if "logit_bias" in sig:
                    kwargs.update(
                        {
                            "temperature": 0.0,
                            "top_p": self.config.top_p,
                            "logit_bias": logit_bias,
                            "repeat_penalty": self.config.repeat_penalty,
                            "repeat_last_n": self.config.repeat_last_n,
                            "stop_on_repetition": self.config.stop_on_repetition,
                            "thought_budget_cap": self.config.thought_budget_cap,
                        }
                    )
                _, raw, cp = self.engine.speculative_probe(
                    f"{TURN_END}\n{MODEL_THOUGHT_PREFIX}",
                    **kwargs,
                )
                return raw, cp, (time.perf_counter() - t0) * 1000.0

            raw, cp, probe_ms = await self._run_sync(_probe)
            parser = StreamResponseParser()
            parser.push(raw)
            parser.flush()
            action = parser.to_model_action()
            act_name = action.action if action else "listen"

            if act_name in {"listen", "idle"}:
                def _rb() -> float:
                    t0 = time.perf_counter()
                    self.engine.rollback_to_audio_span(cp)
                    return (time.perf_counter() - t0) * 1000.0

                rb_ms = await self._run_sync(_rb)
                payload = {
                    "type": "probe_result",
                    "action": act_name,
                    "thought": action.thought if action else "",
                    "rolled_back": True,
                    "probe_ms": round(probe_ms, 1),
                    "rollback_ms": round(rb_ms, 3),
                    "kv_pos": int(self.engine.cur_pos),
                }
                await emit(payload)
                return payload

            await self._run_sync(
                self.engine.decode_text, f"{TURN_END}\n", add_special=False, parse_special=True
            )
            self.engine.in_audio_span = False
            ev = self._stream_event or StreamEvent(voice=VoiceInput(speaker="ゲスト", text=""))
            self._stream_event = None
            tool_resps = await self._finalize_action(
                event=ev,
                action=action,
                raw=raw,
                emit=emit,
                t_start_ms=probe_ms,
                first_token_ms=probe_ms,
                decision_ms=probe_ms,
            )

        if action is not None and tool_resps and action.action == "speak":
            await self.handle_event(StreamEvent(tool_responses=tool_resps), emit=emit, _depth=1)

        return {
            "type": "probe_result",
            "action": act_name,
            "thought": action.thought if action else "",
            "plain_text": action.plain_text if action else "",
            "rolled_back": False,
            "probe_ms": round(probe_ms, 1),
        }

    async def end_audio_stream(
        self,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        auto_silence_followup: bool = True,
    ) -> ModelAction | None:
        """Close the active audio span and stream the model response directly from KV cache."""
        async with self._lock:
            ev = self._stream_event or StreamEvent(
                voice=VoiceInput(speaker="ゲスト", text="")
            )
            self._stream_event = None
            action, tool_resps, _ = await self._finish_span_and_generate(ev, emit)

        if action is not None and tool_resps:
            if action.action == "speak":
                await self.handle_event(StreamEvent(tool_responses=tool_resps), emit=emit, _depth=1)
            elif action.action == "listen":
                self.pending_tool_responses.extend(tool_resps)
        elif action is not None and action.action == "listen" and auto_silence_followup:
            return await self.handle_event(StreamEvent(silence_seconds=1), emit=emit, _depth=1)
        return action

    # ------------------------------------------------------------------
    # Drop-in `handle_event` Compatibility (WAV audio_event & text_event)
    # ------------------------------------------------------------------

    async def handle_event(
        self,
        next_event: StreamEvent,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        next_audio_b64: str | None = None,
        _depth: int = 0,
    ) -> ModelAction | None:
        async with self._lock:
            if self.pending_tool_responses:
                merged = list(self.pending_tool_responses) + list(next_event.tool_responses)
                next_event = next_event.model_copy(update={"tool_responses": merged})
                self.pending_tool_responses.clear()

            if next_audio_b64 and next_event.voice is not None:
                pcm = decode_audio_b64_to_16k_f32(next_audio_b64, is_wav=True)

                def _prefill_wav() -> None:
                    self._ensure_system_prefilled_sync()
                    if self.engine.in_audio_span:
                        self.engine.end_audio_span(f"{TURN_END}\n", compute_last_logits=False)
                    prefix = _v3_stream_prefix(
                        playing_at=next_event.playing_at,
                        system_event=next_event.system_event,
                    )
                    self.engine.begin_audio_span(prefix)
                    self._active_audio_tokens += int(self.engine.push_audio_pcm(pcm, flush_pad=True))

                await self._run_sync(_prefill_wav)
                action, tool_resps, _ = await self._finish_span_and_generate(next_event, emit)
            else:
                def _prefill_text() -> int:
                    self._ensure_system_prefilled_sync()
                    if self.engine.in_audio_span:
                        self.engine.end_audio_span(f"{TURN_END}\n", compute_last_logits=False)
                    turn_str = render_event_turn(next_event, use_audio=False)
                    self.engine.decode_text(turn_str, add_special=False, parse_special=True)
                    kv_start = int(self.engine.cur_pos)
                    self.engine.decode_text(
                        MODEL_THOUGHT_PREFIX,
                        add_special=False,
                        parse_special=True,
                        compute_last_logits=True,
                    )
                    return kv_start

                kv_start = await self._run_sync(_prefill_text)
                action, tool_resps = await self._stream_generate_and_finalize(
                    next_event, emit, has_audio=False, kv_turn_start=kv_start
                )

        if action is not None and tool_resps:
            if action.action == "speak" and _depth < 2:
                await self.handle_event(StreamEvent(tool_responses=tool_resps), emit=emit, _depth=_depth + 1)
            elif action.action == "listen":
                self.pending_tool_responses.extend(tool_resps)
        return action

    async def _finish_span_and_generate(
        self,
        event: StreamEvent,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> tuple[ModelAction | None, list[ToolResponse], int]:
        self._active_audio_turns += 1

        def _end_span_sync() -> int:
            self.engine.end_audio_span(f"{TURN_END}\n", compute_last_logits=False)
            kv_start = int(self.engine.cur_pos)
            self.engine.decode_text(
                MODEL_THOUGHT_PREFIX,
                add_special=False,
                parse_special=True,
                compute_last_logits=True,
            )
            return kv_start

        kv_start = await self._run_sync(_end_span_sync)
        action, tool_resps = await self._stream_generate_and_finalize(
            event, emit, has_audio=True, kv_turn_start=kv_start
        )
        return action, tool_resps, kv_start

    async def _stream_generate_and_finalize(
        self,
        event: StreamEvent,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        has_audio: bool,
        kv_turn_start: int | None = None,
    ) -> tuple[ModelAction | None, list[ToolResponse]]:
        parser = StreamResponseParser()
        await emit(
            {
                "type": "turn_start",
                "backend": "lv1",
                "kv_pos": int(self.engine.cur_pos),
                "has_audio": has_audio,
                "playing_at": event.playing_at,
                "silence_seconds": event.silence_seconds,
            }
        )

        t0 = time.perf_counter()
        first_token_ms: float | None = None
        decision_ms: float | None = None
        first_audio_ms: float | None = None
        raw_parts: list[str] = []
        logit_bias = self._build_logit_bias(event.playing_at)

        stream_tts = bool(
            self.config.stream_tts_clauses
            and self.config.tts_backend not in {"off", "browser"}
        )
        cutter = (
            SentenceCutter(max_clause_chars=self.config.max_clause_chars)
            if stream_tts
            else None
        )
        cancel_ev = asyncio.Event()
        self._speech_cancel_event = cancel_ev
        tts_queue: asyncio.Queue[tuple[int, str, str, list[str]] | None] = asyncio.Queue()
        seen_action: str | None = None
        seen_tags: list[str] = []
        clause_idx = 0
        emitted_tts_clauses = 0

        async def _tts_worker() -> None:
            nonlocal first_audio_ms, emitted_tts_clauses
            while True:
                item = await tts_queue.get()
                if item is None:
                    break
                if cancel_ev.is_set():
                    continue
                c_idx, c_text, c_action, c_tags = item
                t_c0 = time.perf_counter()
                try:
                    wav_bytes = await synthesize_tts_wav(
                        text=c_text,
                        tags=c_tags,
                        backend=self.config.tts_backend,
                        irodori_url=self.irodori_url,
                        edge_voice=self.config.edge_voice,
                        speed=self.config.tts_speed,
                        seed=self.config.tts_seed,
                    )
                except Exception as exc:
                    await emit({"type": "protocol_warning", "message": f"Streaming TTS clause {c_idx} error: {exc}"})
                    continue
                if cancel_ev.is_set() or not wav_bytes:
                    continue
                tts_ms = (time.perf_counter() - t_c0) * 1000.0
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - t0) * 1000.0
                emitted_tts_clauses += 1
                await emit(
                    {
                        "type": "tts_audio",
                        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        "text": c_text,
                        "clause_index": c_idx,
                        "is_streaming_clause": True,
                        "tts_ms": round(tts_ms, 1),
                        "first_audio_ms": round(first_audio_ms, 1),
                        "action": c_action,
                        "tags": c_tags,
                    }
                )

        tts_worker_task = asyncio.create_task(_tts_worker()) if stream_tts else None

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _producer() -> None:
            try:
                sig = inspect.signature(self.engine.generate_stream).parameters
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "logit_bias": logit_bias,
                    "repeat_penalty": self.config.repeat_penalty,
                    "repeat_last_n": self.config.repeat_last_n,
                    "stop_on_repetition": self.config.stop_on_repetition,
                }
                if "thought_budget_cap" in sig:
                    gen_kwargs["thought_budget_cap"] = self.config.thought_budget_cap
                for _, piece in self.engine.generate_stream(**gen_kwargs):
                    loop.call_soon_threadsafe(q.put_nowait, ("piece", piece))
                self.engine.decode_text(f"{TURN_END}\n", add_special=False, parse_special=True)
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("error", exc))

        fut = loop.run_in_executor(self._executor, _producer)
        try:
            while True:
                kind, val = await q.get()
                if kind == "done":
                    break
                if kind == "error":
                    cancel_ev.set()
                    await emit({"type": "error", "message": f"lv1 engine error: {val}"})
                    return None, []
                piece = str(val)
                if not piece:
                    continue
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000.0
                raw_parts.append(piece)
                for pev in parser.push(piece):
                    if pev.kind == "thought":
                        await emit({"type": "thought_delta", "text": pev.value})
                    elif pev.kind == "decision":
                        seen_action = str(pev.value)
                        decision_ms = (time.perf_counter() - t0) * 1000.0
                        await emit(
                            {
                                "type": "decision",
                                "action": pev.value,
                                "ttft_ms": round(first_token_ms or decision_ms, 1),
                                "decision_ms": round(decision_ms, 1),
                            }
                        )
                    elif pev.kind == "tag":
                        seen_tags.append(str(pev.value))
                        await emit({"type": "tag", "value": pev.value})
                    elif pev.kind == "text":
                        await emit({"type": "text_delta", "text": pev.value})
                        if cutter is not None and seen_action not in NO_SPEECH_ACTIONS:
                            for clause in cutter.push(str(pev.value)):
                                tts_queue.put_nowait((clause_idx, clause, seen_action or "speak", list(seen_tags)))
                                clause_idx += 1
                    elif pev.kind == "tool_call":
                        await emit(
                            {
                                "type": "tool_call",
                                "name": pev.value.name,
                                "arguments": pev.value.arguments,
                            }
                        )
                    elif pev.kind == "error":
                        await emit({"type": "protocol_warning", "message": pev.value})
        finally:
            await fut
            if cutter is not None and not cancel_ev.is_set() and seen_action not in NO_SPEECH_ACTIONS:
                for clause in cutter.flush():
                    tts_queue.put_nowait((clause_idx, clause, seen_action or "speak", list(seen_tags)))
                    clause_idx += 1
            if tts_worker_task is not None:
                tts_queue.put_nowait(None)
                await tts_worker_task

        for pev in parser.flush():
            if pev.kind == "error":
                await emit({"type": "protocol_warning", "message": pev.value})

        total_ms = (time.perf_counter() - t0) * 1000.0
        action = parser.to_model_action()
        if action is None:
            await emit(
                {
                    "type": "error",
                    "message": f"No valid action parsed (raw={''.join(raw_parts)[:160]!r}, errors={parser.errors})",
                }
            )
            return None, []

        tool_resps = await self._finalize_action(
            event=event,
            action=action,
            raw="".join(raw_parts),
            emit=emit,
            t_start_ms=total_ms,
            first_token_ms=first_token_ms or total_ms,
            decision_ms=decision_ms or total_ms,
            tts_already_streamed=emitted_tts_clauses > 0,
            first_audio_ms=first_audio_ms,
            kv_turn_start=kv_turn_start if action.action == "speak" else None,
        )
        return action, tool_resps

    async def _finalize_action(
        self,
        event: StreamEvent,
        action: ModelAction | None,
        raw: str,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        t_start_ms: float,
        first_token_ms: float,
        decision_ms: float,
        tts_already_streamed: bool = False,
        first_audio_ms: float | None = None,
        kv_turn_start: int | None = None,
    ) -> list[ToolResponse]:
        if action is None:
            return []
        self.history.append(HistoryEntry(event=event, action=action, audio_b64=None))
        if action.action == "speak" and kv_turn_start is not None:
            self._last_turn_kv_start = kv_turn_start
            self._last_turn_tags = list(action.tags)

        if not tts_already_streamed and action.action not in NO_SPEECH_ACTIONS and action.plain_text.strip():
            try:
                wav_bytes = await synthesize_tts_wav(
                    text=action.plain_text,
                    tags=action.tags,
                    backend=self.config.tts_backend,
                    irodori_url=self.irodori_url,
                    edge_voice=self.config.edge_voice,
                    speed=self.config.tts_speed,
                    seed=self.config.tts_seed,
                )
                if wav_bytes:
                    await emit(
                        {
                            "type": "tts_audio",
                            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                            "text": action.plain_text,
                            "action": action.action,
                            "tags": action.tags,
                        }
                    )
            except Exception as exc:
                await emit({"type": "protocol_warning", "message": f"TTS synthesis fallback/error: {exc}"})

        tool_responses: list[ToolResponse] = []
        if action.tool_calls:
            for tc in action.tool_calls:
                tr = await self.tool_executor.execute(tc)
                tool_responses.append(tr)
                await emit(
                    {
                        "type": "tool_response",
                        "name": tr.name,
                        "response": tr.response,
                        "memos": list(self.tool_executor.memos),
                    }
                )

        await emit(
            {
                "type": "turn_end",
                "backend": "lv1",
                "kv_pos": int(self.engine.cur_pos),
                "action": action.action,
                "thought": action.thought,
                "plain_text": action.plain_text,
                "tags": action.tags,
                "tool_calls": [tc.model_dump() for tc in action.tool_calls],
                "ttft_ms": round(first_token_ms, 1),
                "decision_ms": round(decision_ms, 1),
                "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
                "total_ms": round(t_start_ms, 1),
                "history_len": len(self.history),
                "raw": raw,
            }
        )

        # Mid-term conversation durability: summarize & reset KV cache when audio/KV thresholds are hit.
        n_ctx = int(getattr(getattr(self.engine, "cfg", None), "n_ctx", 8192))
        active_audio_sec = self._active_audio_tokens / 25.0
        if (
            self.config.auto_summary_reset
            and action.action == "speak"
            and not tool_responses
            and (
                self._active_audio_turns >= self.config.summary_reset_threshold
                or active_audio_sec >= self.config.summary_reset_seconds
                or int(self.engine.cur_pos) >= int(n_ctx * 0.75)
            )
        ):
            await self._summarize_and_reset(emit)

        return tool_responses

    async def _summarize_and_reset(self, emit: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        """Summarize the live KV conversation, reset KV cache, and re-prefill persona + memory + last turn."""
        def _compact_sync() -> tuple[str, int]:
            summary_prompt = (
                f"{TURN_START}user\n"
                "これまでの会話を、次の返答に必要な事実・話題だけ2〜3行の短い日本語箇条書きに要約してください。"
                "余計な前置きや制御トークンは書かないでください。"
                f"{TURN_END}\n{TURN_START}model\n<|channel>thought\n<channel|>"
            )
            self.engine.decode_text(
                summary_prompt, add_special=False, parse_special=True, compute_last_logits=True
            )
            pieces = [
                piece
                for _, piece in self.engine.generate_stream(
                    max_new_tokens=128,
                    temperature=0.2,
                    top_p=0.9,
                )
            ]
            raw_summary = "".join(pieces).strip()
            p = StreamResponseParser()
            p.push(raw_summary if "<channel|>" in raw_summary else f"<channel|>{raw_summary}")
            p.flush()
            parsed_sum = p.to_model_action()
            summary = (parsed_sum.plain_text.strip() if parsed_sum and parsed_sum.plain_text.strip() else raw_summary)
            if summary:
                self.conversation_summary = summary

            last_entry = self.history[-1] if self.history else None
            self.history.clear()
            self._reset_sync()
            self._ensure_system_prefilled_sync()

            if last_entry is not None:
                ev = last_entry.event
                if ev.voice is not None and not (ev.voice.text and ev.voice.text.strip()):
                    ev = ev.model_copy(
                        update={
                            "voice": VoiceInput(
                                status=ev.voice.status,
                                speaker=ev.voice.speaker,
                                text="(直前の発話音声)",
                                audio_path=None,
                            )
                        }
                    )
                seed_ev = render_event_turn(ev, use_audio=False)
                self.engine.decode_text(seed_ev, add_special=False, parse_special=True)
                kv_start = int(self.engine.cur_pos)
                self.engine.decode_text(render_model_turn(last_entry.action), add_special=False, parse_special=True)
                self.history.append(HistoryEntry(event=ev, action=last_entry.action, audio_b64=None))
                if last_entry.action.action == "speak":
                    self._last_turn_kv_start = kv_start
                    self._last_turn_tags = list(last_entry.action.tags)

            return self.conversation_summary, int(self.engine.cur_pos)

        summary, new_kv_pos = await self._run_sync(_compact_sync)
        await emit(
            {
                "type": "summary_reset",
                "backend": "lv1",
                "summary": summary or "(履歴リセット)",
                "kv_pos": new_kv_pos,
            }
        )
