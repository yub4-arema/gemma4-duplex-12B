"""WebSocket server behaviour while generation, playback and listening overlap.

Ordering is deterministic: the fake engine holds reply generation until the server has handled the
messages a test sent, instead of relying on timing.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import Callable

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocket  # noqa: E402

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import AUDIO, TOKEN, StrictKVEngine, pcm_tick  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    TURN_END,
)
from tofu_duplex.server import STEP_SAMPLES, create_app  # noqa: E402
from tofu_duplex.session import SessionConfig  # noqa: E402

FRAMES_PER_STEP = STEP_SAMPLES // AUDIO_FRAME_SAMPLES
TIMEOUT_S = 10.0


class _Wire:
    """Counts what the server has finished handling: a message is handled once it asks for the next."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.audio_delivered = 0
        self.audio_handled = 0
        self.disconnected = False

    def wait(self, predicate: Callable[[], bool]) -> None:
        with self.cond:
            assert self.cond.wait_for(predicate, timeout=TIMEOUT_S), "server never consumed the messages"


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    log = _Wire()
    original = WebSocket.receive

    async def receive(ws: WebSocket):
        with log.cond:
            log.audio_handled = log.audio_delivered
            log.cond.notify_all()
        message = await original(ws)
        with log.cond:
            log.audio_delivered += bool(message.get("bytes"))
            log.disconnected |= message.get("type") == "websocket.disconnect"
            log.cond.notify_all()
        return message

    monkeypatch.setattr(WebSocket, "receive", receive)
    return log


class _ServerEngine(StrictKVEngine):
    """Strict KV fake that can hold a reply at its start and remembers the PCM behind each KV slot."""

    def __init__(self) -> None:
        super().__init__()
        self.hold: Callable[[], None] | None = None
        self.pcm_by_slot: dict[bytes, np.ndarray] = {}

    def say(self, text: str) -> None:
        self.generation.extend([self.tokenize(c)[0] for c in text] + [TURN_END])

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        if self.hold is not None and list(tokens) == [ACT_SPEAK]:
            hold, self.hold = self.hold, None
            hold()
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int:
        first = len(self.push_log)
        n = super().push_audio_pcm(pcm_f32, flush_pad=flush_pad)
        pcm = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        for i, sig in enumerate(self.push_log[first:]):
            self.pcm_by_slot[sig] = pcm[i * AUDIO_FRAME_SAMPLES : (i + 1) * AUDIO_FRAME_SAMPLES].copy()
        return n

    def live_frames(self) -> int:
        return len(self.audio_blocks()[-1])

    def kv_text(self) -> str:
        return "".join(self.token_to_piece(int(v)) for kind, v in self.slots if kind == TOKEN)


def _app(engine: _ServerEngine, asr_fn=None, replace_history_with_asr: bool = False):
    app = create_app(
        engine,
        asr_fn=asr_fn,
        session_cfg=SessionConfig(temperature=0.0),
        replace_history_with_asr=replace_history_with_asr,
    )
    return app, TestClient(app)


def _bytes(pcm: np.ndarray) -> bytes:
    return (pcm * 32767.0).astype("<i2").tobytes()


def _step(counter: int) -> bytes:
    return _bytes(pcm_tick(counter, FRAMES_PER_STEP))


def _until(ws, kind: str, seen: list[dict] | None = None) -> dict:
    for _ in range(100):
        msg = ws.receive_json()
        if seen is not None:
            seen.append(msg)
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"never received {kind}")


def _speak(ws, engine: _ServerEngine, counter: int, reply: str) -> list[dict]:
    """One user utterance answered with `reply`; returns every message up to `reply.done`."""
    engine.say(reply)
    engine.decisions.append(ACT_SPEAK)
    ws.send_bytes(_step(counter))
    seen: list[dict] = []
    _until(ws, "reply.done", seen)
    return seen


def _assert_kv_consistent(app, engine: _ServerEngine) -> None:
    assert engine.violations == [] and engine.literal_pad_decodes == 0
    assert app.state.runtime.session.trace_tokens() == engine.expected_trace()


def test_in_generation_barge_in_stops_before_any_clause(wire: _Wire) -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_bytes(_step(2))  # the user cuts in while the reply is being generated
        seen: list[dict] = []
        yielded = _until(ws, "yield", seen)
        assert yielded["reason"] == "in_gen_barge_in"
        assert [m["type"] for m in seen] == ["decision", "yield"]

        turn = app.state.runtime.session.history[-1]
        assert (turn.user_text, turn.user_audio_n_tokens, turn.ai_text) == (None, FRAMES_PER_STEP, "")
        # The turn keeps its audio and the barge-in audio is carried into the new listening span.
        assert [len(b) for b in engine.audio_blocks()] == [FRAMES_PER_STEP, FRAMES_PER_STEP]
        _assert_kv_consistent(app, engine)

        # The client's own stop arrives late and must not rewrite or erase anything.
        before = list(engine.slots)
        ws.send_json({"type": "playback.stopped", "spokenPrefix": "こんにちは", "triggeredByYield": True})
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert engine.slots == before and app.state.runtime.session.history[-1].ai_text == ""

        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(3))
        _until(ws, "decision")
        assert engine.live_frames() == 2 * FRAMES_PER_STEP


def test_unaligned_pcm_during_generation_is_neither_lost_nor_reordered(wire: _Wire) -> None:
    t = np.arange(4 * STEP_SAMPLES, dtype=np.float32) / 16000.0
    signal = (0.05 * np.sin(2.0 * np.pi * (200.0 + 300.0 * t) * t)).astype(np.float32)
    cuts = [0, 1234, 5235, 5238, 10238, 3 * STEP_SAMPLES + 1000]
    pieces = [signal[a:b] for a, b in zip(cuts, cuts[1:])]
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.extend([ACT_SPEAK] + [ACT_LISTEN] * 20)
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 1 + len(pieces))
        ws.send_bytes(_step(1))
        for piece in pieces:
            ws.send_bytes(_bytes(piece))
        _until(ws, "reply.done")
        assert engine.live_frames() == 3 * FRAMES_PER_STEP  # 1000 samples wait for a whole step

        ws.send_bytes(_bytes(signal[cuts[-1] :]))
        _until(ws, "decision")
        live = engine.audio_blocks()[-1]
        assert len(live) == 4 * FRAMES_PER_STEP
        heard = np.concatenate([engine.pcm_by_slot[sig] for sig in live])
        np.testing.assert_allclose(heard, signal, atol=5e-3)
        _assert_kv_consistent(app, engine)


def test_disconnect_during_generation_leaves_a_usable_session(wire: _Wire) -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    started = threading.Event()
    released = threading.Event()

    def hold() -> None:
        started.set()
        wire.wait(lambda: wire.disconnected)
        released.set()

    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。")
            engine.decisions.append(ACT_SPEAK)
            engine.hold = hold
            ws.send_bytes(_step(1))
            _until(ws, "decision")
            assert started.wait(10)  # the decision is sent before the reply starts
        # A server exception would surface when the block above closes.
        with client.websocket_connect("/v1/duplex") as ws:
            ws.send_json({"type": "session.start", "system_text": "固定"})
            _until(ws, "session.ready")
            assert released.is_set()
            engine.decisions.append(ACT_LISTEN)
            ws.send_bytes(_step(2))
            _until(ws, "decision")
            session = app.state.runtime.session
            assert session.playing is False and session.history == []
            assert engine.live_frames() == FRAMES_PER_STEP
            _assert_kv_consistent(app, engine)


def test_spoken_prefix_replaces_the_reply_and_keeps_the_user_audio() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen = _speak(ws, engine, 1, "こんにちは。")
        assert [m["text"] for m in seen if m["type"] == "clause"] == ["こんにちは。"]
        ws.send_json({"type": "playback.stopped", "spokenPrefix": "こん"})
        _until(ws, "listening.resumed")
        assert app.state.runtime.session.history[-1].ai_text == "こん"
        assert "こん" in engine.kv_text() and "こんに" not in engine.kv_text()
        assert [len(b) for b in engine.audio_blocks()] == [FRAMES_PER_STEP, 0]
        _assert_kv_consistent(app, engine)


def test_asr_hears_only_the_current_utterance() -> None:
    """Playback-time audio and dropped silence must not reach the transcript of the next turn."""
    heard: list[int] = []

    def asr(pcm: np.ndarray) -> str:
        heard.append(pcm.size // AUDIO_FRAME_SAMPLES)
        return "もじおこし"

    engine = _ServerEngine()
    app, client = _app(engine, asr_fn=asr, replace_history_with_asr=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen = _speak(ws, engine, 1, "はい。")
        for i in range(3):  # silence while the reply plays
            engine.decisions.append(ACT_IDLE)
            ws.send_bytes(_step(10 + i))
            _until(ws, "decision", seen)
        ws.send_json({"type": "playback.stopped", "spokenPrefix": "はい。"})
        _until(ws, "listening.resumed", seen)
        for i in range(4):  # silence before the next utterance is dropped down to the lookback
            engine.decisions.append(ACT_IDLE)
            ws.send_bytes(_step(20 + i))
            _until(ws, "decision", seen)
        seen += _speak(ws, engine, 30, "うん。")
        while sum(m["type"] == "transcript.ready" for m in seen) < 2:
            _until(ws, "transcript.ready", seen)
        lookback = SessionConfig().idle_lookback_frames
        assert heard == [FRAMES_PER_STEP, lookback + FRAMES_PER_STEP]
        assert [t.user_text for t in app.state.runtime.session.history] == ["もじおこし", "もじおこし"]


def test_playback_yield_is_announced_once_per_playback() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for turn in range(2):
            _speak(ws, engine, 10 * turn, "はい。")
            seen: list[dict] = []
            for i in range(3):  # the user keeps talking until the client confirms the stop
                engine.decisions.append(ACT_YIELD)
                ws.send_bytes(_step(10 * turn + i + 1))
                _until(ws, "decision", seen)
            ws.send_json({"type": "playback.stopped", "spokenPrefix": "は", "triggeredByYield": True})
            resumed = _until(ws, "listening.resumed", seen)
            assert [m["reason"] for m in seen if m["type"] == "yield"] == ["playing_barge_in"], turn
            assert resumed["carryover_tokens"] == 3 * FRAMES_PER_STEP
            _assert_kv_consistent(app, engine)


def test_judge_with_foreign_audio_history_keeps_the_live_stream() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        _until(ws, "decision")
        live = engine.audio_blocks()[-1]
        response = client.post(
            "/v1/judge",
            json={"user_text": "コメント", "history": [{"user_text": None, "user_audio_n_tokens": 6, "ai_text": "はい"}]},
        )
        assert response.status_code == 200
        assert engine.audio_blocks()[-1] == live and sum(kind == AUDIO for kind, _ in engine.slots) == len(live)
        _assert_kv_consistent(app, engine)
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(2))
        _until(ws, "decision")
        assert engine.live_frames() == 2 * FRAMES_PER_STEP


def test_text_only_client_returns_to_listening_each_turn_without_playing_audio() -> None:
    """A muted /talk page answers reply.done with an immediate playback.stopped(full text)."""
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for turn, text in enumerate(["こんにちは。", "元気です。", "ありがとう。"]):
            seen = _speak(ws, engine, 10 * turn, text)
            done = [m for m in seen if m["type"] == "reply.done"][0]
            ws.send_json({
                "type": "playback.stopped", "playback_id": done.get("playback_id"),
                "spokenPrefix": done["text"], "triggeredByYield": False,
            })
            _until(ws, "listening.resumed")
            session = app.state.runtime.session
            assert session.playing is False
            assert session.history[-1].ai_text == done["text"]
            _assert_kv_consistent(app, engine)
        assert len(session.history) == 3
