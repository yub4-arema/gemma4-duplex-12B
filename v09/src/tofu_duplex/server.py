"""Clean-room FastAPI + WebSocket server (`tofu-duplex`, port 8083) for `v09`.

Exposes:
- `GET /health`: readiness, decision mode, model metadata, and tokenizer bijection status.
- `POST /v1/judge`: Tofulive text turns (comment / manual / topic / Thinker memo) via `DuplexSession.generate_text_turn`.
- `WS /v1/duplex`: continuous 16 kHz PCM streaming, 240 ms probe decisions, clause streaming, P0-3 `ACT_YIELD` barge-in, `playback.started` / `playback.stopped` (`spokenPrefix`), and non-blocking async CPU ASR (`transcript.ready`).

A voice reply carries `utterance_id` (`clause`, `reply.done`, `transcript.ready`) and is played back under
`playback_id = "u<utterance_id>"`; a text turn is played back under the id its `playback.started` names.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
import io
import itertools
import json
from pathlib import Path
import threading
from typing import Any, Callable, Sequence
import urllib.request
import uuid
import wave

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
import numpy as np

from .probe import OptionCProbe, parse_bias
from .protocol import (
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    CONTROL_NAMES,
    STEP_FRAMES,
    HistoryTurn,
)
from .session import AudioEngineLike, DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 samples = 240 ms @ 16 kHz

AsrFn = Callable[[np.ndarray], str]
EngineOrFactory = AudioEngineLike | Callable[[], AudioEngineLike]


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
    ) -> None:
        self._engine_or_factory = engine_or_factory
        self._engine: AudioEngineLike | None = None if callable(engine_or_factory) else engine_or_factory
        self.asr_fn = asr_fn
        self.probe = probe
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
                self.session = DuplexSession(self._engine, cfg=self.session_cfg, probe=self.probe)
                self.session.start()
            return self._engine

    def close(self) -> None:
        self.asr_executor.shutdown(wait=False)
        with self.kv_lock:
            if self._engine is not None and hasattr(self._engine, "close"):
                self._engine.close()

    def health_info(self) -> dict[str, Any]:
        eng = self.ensure_ready()
        cfg = getattr(eng, "cfg", None)
        return {
            "status": "ok",
            "ready": True,
            "mode": "option_c" if self.probe is not None else "control_token",
            "model": str(getattr(cfg, "model_path", "unknown")),
            "n_ctx": int(getattr(cfg, "n_ctx", 0)),
            "vocab_size": int(getattr(eng, "vocab_size", 0)),
            "tokenizer_status": getattr(eng, "tokenizer_status", None),
        }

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
            res = self.session.generate_text_turn(prompt_text)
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
) -> FastAPI:
    """Create the clean-room FastAPI application for `tofu-duplex` (`:8083`).

    `probe` selects Option C; without it decisions are control tokens.
    """
    runtime = DuplexRuntime(engine_factory_or_engine, asr_fn=asr_fn, session_cfg=session_cfg, probe=probe)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.ensure_ready()
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(title="tofu-duplex", version="0.9.0", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/health")
    async def get_health() -> dict[str, Any]:
        return await asyncio.to_thread(runtime.health_info)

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
        in_gen_pcm_queue: list[np.ndarray] = []
        in_gen_pcm_lock = threading.Lock()
        active_asr_tasks: set[asyncio.Task[None]] = set()
        ws_send_lock = asyncio.Lock()
        deferred: deque[Any] = deque()  # received during generation, handled after it
        recv_task: asyncio.Task[Any] | None = None
        yield_sent = False
        playback_id: str | None = None  # what the client is playing while the session is `playing`
        utterance_ids = itertools.count(1)

        async def _send_json(payload: dict[str, Any]) -> None:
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
                        return turn_id is not None and runtime.session.replace_user_audio_with_asr(turn_id, clean)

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

        def _pop_in_gen_pcm() -> np.ndarray | None:
            """Hand whole 240 ms steps to the P0-3 probe; a partial step stays queued."""
            with in_gen_pcm_lock:
                if not in_gen_pcm_queue:
                    return None
                arr = np.concatenate(in_gen_pcm_queue)
                in_gen_pcm_queue.clear()
                usable = arr.size - arr.size % STEP_SAMPLES
                if usable < arr.size:
                    in_gen_pcm_queue.append(arr[usable:])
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
                    samples = _decode_pcm_bytes(msg["bytes"], pcm_format)
                    with in_gen_pcm_lock:
                        in_gen_pcm_queue.append(samples)
                    continue
                deferred.append(msg)
                if msg.get("type") == "websocket.disconnect":
                    break
            return await job

        async def _reply(audio_tokens: int, utt_arr: np.ndarray) -> None:
            nonlocal pcm_buf, yield_sent, playback_id
            turn: asyncio.Future[int | None] = asyncio.get_running_loop().create_future()
            utterance_id = next(utterance_ids)
            _spawn_asr(utt_arr, turn, utterance_id)
            clauses: list[str] = []

            def _generate_sync() -> tuple[Any, int | None]:
                with runtime.kv_lock:
                    assert runtime.session is not None
                    user_toks = audio_tokens or (utt_arr.size // AUDIO_FRAME_SAMPLES)
                    gen_res = runtime.session.generate_reply(
                        on_clause=clauses.append,
                        pop_incoming_pcm=_pop_in_gen_pcm,
                    )
                    if gen_res.interrupted:
                        # No clause has been sent yet, so the user has heard none of this reply.
                        runtime.session.transition_playing_to_listening(
                            spoken_prefix="",
                            triggered_by_yield=True,
                            interrupted_user_audio_n_tokens=user_toks,
                        )
                    else:
                        runtime.session.enter_playing(
                            user_turn_text=None,
                            user_audio_n_tokens=user_toks,
                            ai_text=gen_res.text,
                        )
                    return gen_res, runtime.session.committed_turn_id

            # Audio already received but not yet stepped also arrived after the end of the turn.
            with in_gen_pcm_lock:
                in_gen_pcm_queue.clear()
                in_gen_pcm_queue.append(pcm_buf)
            turn_id: int | None = None
            try:
                gen_res, turn_id = await _run_while_receiving(_generate_sync)
            finally:
                turn.set_result(turn_id)
            with in_gen_pcm_lock:
                pcm_buf = np.concatenate(in_gen_pcm_queue) if in_gen_pcm_queue else np.zeros(0, dtype=np.float32)
                in_gen_pcm_queue.clear()
            yield_sent = False

            if any(m.get("type") == "websocket.disconnect" for m in deferred):
                raise WebSocketDisconnect()
            if gen_res.interrupted:
                playback_id = None
                await _send_json(
                    {
                        "type": "yield",
                        "reason": "in_gen_barge_in",
                        "text": gen_res.text,
                        "utterance_id": utterance_id,
                    }
                )
                return
            playback_id = f"u{utterance_id}"
            for c_idx, clause in enumerate(clauses):
                await _send_json({"type": "clause", "index": c_idx, "text": clause, "utterance_id": utterance_id})
            await _send_json(
                {
                    "type": "reply.done",
                    "text": gen_res.text,
                    "stopped_reason": gen_res.stopped_reason,
                    "utterance_id": utterance_id,
                }
            )

        try:
            while True:
                msg = await _next_message()
                if msg.get("type") == "websocket.disconnect":
                    break

                if msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    mtype = str(data.get("type") or "")
                    if mtype in ("session.start", "session.config"):
                        pcm_format = str(data.get("pcm_format") or pcm_format)
                        sys_txt = str(data.get("system_text") or "")
                        hist = _parse_history(data.get("history"))

                        def _start_sess() -> None:
                            with runtime.kv_lock:
                                assert runtime.session is not None
                                runtime.session.system_text = sys_txt
                                runtime.session.history = hist
                                runtime.session.start()

                        await asyncio.to_thread(_start_sess)
                        pcm_buf = np.zeros(0, dtype=np.float32)
                        yield_sent = False
                        playback_id = None
                        await _send_json(
                            {
                                "type": "session.ready",
                                "sample_rate": 16000,
                                "step_frames": STEP_FRAMES,
                                "pcm_format": pcm_format,
                            }
                        )
                    elif mtype == "playback.started":
                        # A text turn (`/v1/judge`) is about to be heard: listen over it, so it can be yielded.
                        user_text = str(data.get("userText") or data.get("user_text") or "")
                        ai_text = str(data.get("text") or "")
                        wanted = str(data.get("playback_id") or "")

                        def _announce() -> bool:
                            with runtime.kv_lock:
                                assert runtime.session is not None
                                # Why not enter playback over the user's speech: it would be dropped unanswered.
                                if runtime.session.playing or runtime.session.speech_seen_in_span:
                                    return False
                                runtime.session.enter_playing(
                                    user_turn_text=user_text, user_audio_n_tokens=None, ai_text=ai_text
                                )
                                return True

                        accepted = await asyncio.to_thread(_announce)
                        if accepted:
                            playback_id = wanted or None
                            yield_sent = False
                        await _send_json(
                            {"type": "playback.accepted" if accepted else "playback.rejected", "playback_id": wanted}
                        )
                    elif mtype == "playback.stopped":
                        stopped_id = str(data.get("playback_id") or "")
                        if stopped_id and stopped_id != playback_id:
                            # A stop for a playback that is already over must not end the current one.
                            await _send_json({"type": "listening.resumed", "carryover_tokens": 0})
                            continue
                        spoken = str(data.get("spokenPrefix") or data.get("spoken_prefix") or "")
                        by_yield = bool(data.get("triggeredByYield") or data.get("triggered_by_yield") or False)

                        def _resume() -> int:
                            with runtime.kv_lock:
                                assert runtime.session is not None
                                return runtime.session.transition_playing_to_listening(
                                    spoken_prefix=spoken,
                                    triggered_by_yield=by_yield,
                                )

                        carry_toks = await asyncio.to_thread(_resume)
                        yield_sent = False
                        playback_id = None
                        await _send_json({"type": "listening.resumed", "carryover_tokens": carry_toks})
                    continue

                raw_bytes = msg.get("bytes")
                if not raw_bytes:
                    continue
                samples = _decode_pcm_bytes(raw_bytes, pcm_format)
                if samples.size == 0:
                    continue
                pcm_buf = np.concatenate([pcm_buf, samples]) if pcm_buf.size else samples

                while pcm_buf.size >= STEP_SAMPLES:
                    chunk = pcm_buf[:STEP_SAMPLES].copy()
                    pcm_buf = pcm_buf[STEP_SAMPLES:]

                    def _step_once() -> tuple[Any, bool, np.ndarray]:
                        with runtime.kv_lock:
                            assert runtime.session is not None
                            res = runtime.session.step_audio(chunk, auto=True)
                            return res, bool(runtime.session.playing), runtime.session.listening_pcm()

                    probe_res, is_playing, utt_arr = await asyncio.to_thread(_step_once)
                    if probe_res is None:
                        continue

                    await _send_json(
                        {
                            "type": "decision",
                            "decision": probe_res.decision,
                            "name": CONTROL_NAMES.get(probe_res.decision, str(probe_res.decision)),
                            "raw_decision": probe_res.raw_decision,
                            "dropped_idle": probe_res.dropped_idle,
                            "fallback_speak": probe_res.fallback_speak,
                            "logits": probe_res.logits_summary,
                        }
                    )

                    if is_playing and probe_res.decision == ACT_YIELD:
                        # The session keeps listening until `playback.stopped`; ask for the stop once.
                        if not yield_sent:
                            yield_sent = True
                            await _send_json(
                                {"type": "yield", "reason": "playing_barge_in", "playback_id": playback_id}
                            )
                    elif (not is_playing) and probe_res.decision == ACT_SPEAK:
                        await _reply(probe_res.audio_tokens_in_turn, utt_arr)
        except WebSocketDisconnect:
            pass
        finally:
            if recv_task is not None:
                recv_task.cancel()
            for t in list(active_asr_tasks):
                t.cancel()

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
    return p.parse_args(argv)


def build_session_config(args: argparse.Namespace, probe: OptionCProbe | None = None) -> SessionConfig:
    """Defaults, then the probe bundle's calibration, then explicit CLI values."""
    cfg = SessionConfig(**probe.session_config_overrides()) if probe else SessionConfig()
    cli = {
        "speech_onset_confirm_ticks": args.onset_confirm,
        "speak_confirm_ticks": args.speak_confirm,
        "yield_confirm_ticks": args.yield_confirm,
        "listening_bias": args.listening_bias,
        "playing_bias": args.playing_bias,
    }
    return replace(cfg, **{k: v for k, v in cli.items() if v is not None})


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
    app = create_app(
        lambda: Gemma4AudioEngine(cfg),
        asr_fn=make_http_asr(args.asr_url, args.asr_model) if args.asr_url else None,
        session_cfg=build_session_config(args, probe),
        probe=probe,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
