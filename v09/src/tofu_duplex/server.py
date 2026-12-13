"""Clean-room FastAPI + WebSocket server (`tofu-duplex`, port 8083) for `v09`.

Exposes:
- `GET /health`: readiness, model metadata, and tokenizer bijection status.
- `POST /v1/judge`: Tofulive text turns (comment / manual / topic / Thinker memo) via `DuplexSession.generate_text_turn`.
- `WS /v1/duplex`: continuous 16 kHz PCM streaming, 240 ms probe decisions, clause streaming, P0-3 `ACT_YIELD` barge-in, `playback.stopped` (`spokenPrefix`), and non-blocking async CPU ASR (`transcript.ready`).
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
import numpy as np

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


class DuplexRuntime:
    """Thread-safe coordinator around a single Gemma 4 KV cache and `DuplexSession`."""

    def __init__(
        self,
        engine_or_factory: EngineOrFactory,
        asr_fn: AsrFn | None = None,
        session_cfg: SessionConfig | None = None,
    ) -> None:
        self._engine_or_factory = engine_or_factory
        self._engine: AudioEngineLike | None = None if callable(engine_or_factory) else engine_or_factory
        self.asr_fn = asr_fn
        self.session_cfg = session_cfg or SessionConfig()
        self.kv_lock = threading.Lock()
        self.session: DuplexSession | None = None
        self.asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tofu-asr")

    def ensure_ready(self) -> AudioEngineLike:
        with self.kv_lock:
            if self._engine is None:
                assert callable(self._engine_or_factory)
                self._engine = self._engine_or_factory()
            if self.session is None:
                self.session = DuplexSession(self._engine, cfg=self.session_cfg)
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
) -> FastAPI:
    """Create the clean-room FastAPI application for `tofu-duplex` (`:8083`)."""
    runtime = DuplexRuntime(engine_factory_or_engine, asr_fn=asr_fn, session_cfg=session_cfg)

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
        utterance_pcm: list[np.ndarray] = []
        in_gen_pcm_queue: list[np.ndarray] = []
        in_gen_pcm_lock = threading.Lock()
        active_asr_tasks: set[asyncio.Task[None]] = set()
        ws_send_lock = asyncio.Lock()

        async def _send_json(payload: dict[str, Any]) -> None:
            async with ws_send_lock:
                await websocket.send_text(json.dumps(payload, ensure_ascii=False))

        async def _run_async_asr(audio_arr: np.ndarray) -> None:
            if runtime.asr_fn is None or audio_arr.size == 0:
                return
            loop = asyncio.get_running_loop()
            try:
                transcript = await loop.run_in_executor(runtime.asr_executor, runtime.asr_fn, audio_arr)
                clean = (transcript or "").strip()
                if not clean:
                    return
                def _replace() -> bool:
                    with runtime.kv_lock:
                        assert runtime.session is not None
                        return runtime.session.replace_last_user_audio_with_asr(clean)

                replaced = await asyncio.to_thread(_replace)
                await _send_json({"type": "transcript.ready", "text": clean, "replaced": replaced})
            except Exception as exc:
                await _send_json({"type": "asr.error", "message": str(exc)})

        def _spawn_asr(audio_arr: np.ndarray) -> None:
            if runtime.asr_fn is None or audio_arr.size == 0:
                return
            task = asyncio.create_task(_run_async_asr(audio_arr))
            active_asr_tasks.add(task)
            task.add_done_callback(active_asr_tasks.discard)

        def _pop_in_gen_pcm() -> np.ndarray | None:
            with in_gen_pcm_lock:
                if not in_gen_pcm_queue:
                    return None
                arr = np.concatenate(in_gen_pcm_queue)
                in_gen_pcm_queue.clear()
                return arr

        try:
            while True:
                msg = await websocket.receive()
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
                        utterance_pcm.clear()
                        await _send_json(
                            {
                                "type": "session.ready",
                                "sample_rate": 16000,
                                "step_frames": STEP_FRAMES,
                                "pcm_format": pcm_format,
                            }
                        )
                    elif mtype == "playback.stopped":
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
                    utterance_pcm.append(chunk)

                    def _step_once() -> tuple[Any, bool]:
                        with runtime.kv_lock:
                            assert runtime.session is not None
                            res = runtime.session.step_audio(chunk, auto=True)
                            return res, bool(runtime.session.playing)

                    probe_res, is_playing = await asyncio.to_thread(_step_once)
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
                        await _send_json({"type": "yield", "reason": "playing_barge_in"})
                    elif (not is_playing) and probe_res.decision == ACT_SPEAK:
                        utt_arr = np.concatenate(utterance_pcm) if utterance_pcm else np.zeros(0, dtype=np.float32)
                        utterance_pcm.clear()
                        _spawn_asr(utt_arr)

                        clauses: list[str] = []

                        def _generate_sync() -> tuple[Any, int]:
                            with runtime.kv_lock:
                                assert runtime.session is not None
                                user_toks = probe_res.audio_tokens_in_turn or (utt_arr.size // AUDIO_FRAME_SAMPLES)
                                gen_res = runtime.session.generate_reply(
                                    on_clause=clauses.append,
                                    pop_incoming_pcm=_pop_in_gen_pcm,
                                )
                                if gen_res.interrupted:
                                    runtime.session.transition_playing_to_listening(
                                        spoken_prefix=gen_res.text,
                                        triggered_by_yield=True,
                                        interrupted_user_audio_n_tokens=user_toks,
                                    )
                                else:
                                    runtime.session.enter_playing(
                                        user_turn_text=None,
                                        user_audio_n_tokens=user_toks,
                                        ai_text=gen_res.text,
                                    )
                                return gen_res, user_toks

                        gen_res, _ = await asyncio.to_thread(_generate_sync)
                        for c_idx, clause in enumerate(clauses):
                            await _send_json({"type": "clause", "index": c_idx, "text": clause})
                        if gen_res.interrupted:
                            await _send_json(
                                {
                                    "type": "yield",
                                    "reason": "in_gen_barge_in",
                                    "text": gen_res.text,
                                }
                            )
                        else:
                            await _send_json(
                                {
                                    "type": "reply.done",
                                    "text": gen_res.text,
                                    "stopped_reason": gen_res.stopped_reason,
                                }
                            )
        except WebSocketDisconnect:
            pass
        finally:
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
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import uvicorn

    from .llama_engine import EngineConfig, Gemma4AudioEngine

    args = parse_args(argv)
    cfg = EngineConfig(
        model_path=str(args.model),
        mmproj_path=str(args.mmproj),
        n_ctx=args.n_ctx,
        kv_q8_0=True,
        swa_full=True,
        require_patched_tokens=args.require_patched,
    )
    app = create_app(lambda: Gemma4AudioEngine(cfg))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
