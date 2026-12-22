"""Deterministic WebSocket wiring tests for automatic backchannel events."""

from __future__ import annotations

import ast
from collections import deque
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_backchannel_head import FakeBcEngine, constant_bc_member, tone, write_bundle
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import ACT_LISTEN, ACT_SPEAK, AUDIO_FRAME_SAMPLES, STEP_FRAMES, TURN_END
from tofu_duplex.server import GuardConfig, STEP_SAMPLES, create_app
from tofu_duplex.session import SessionConfig


def _pcm_bytes(pcm: np.ndarray) -> bytes:
    return (pcm * 32767.0).astype("<i2").tobytes()


def _listen_chunk() -> bytes:
    return _pcm_bytes(tone(ACT_LISTEN))


def _speak_chunk() -> bytes:
    return _pcm_bytes(tone(ACT_SPEAK))


def _silent_chunk() -> bytes:
    return np.zeros(STEP_SAMPLES, dtype=np.int16).tobytes()


def _quiet_listen_chunk() -> bytes:
    """Probe-level LISTEN whose RMS is below the server guard's silence gate."""
    pcm = np.zeros(STEP_SAMPLES, dtype=np.float32)
    for i in range(STEP_FRAMES):
        pcm[i * AUDIO_FRAME_SAMPLES] = 0.08
    return _pcm_bytes(pcm)


def _until(ws, kind: str, seen: list[dict] | None = None) -> dict:
    for _ in range(100):
        msg = ws.receive_json()
        if seen is not None:
            seen.append(msg)
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"never received {kind}")


def _start(ws) -> None:
    ws.send_json({"type": "session.start", "system_text": "固定"})
    _until(ws, "session.ready")


class ServerBcEngine(FakeBcEngine):
    """Fake engine with deterministic reply-token logits for server-side generation."""

    def __init__(self) -> None:
        super().__init__()
        self._pieces: dict[int, str] = {}
        self._ids: dict[str, int] = {}
        self._next_id = 300
        self.generation: deque[int] = deque()
        self._logits: np.ndarray | None = None

    def _intern(self, piece: str) -> int:
        if piece not in self._ids:
            self._ids[piece] = self._next_id
            self._pieces[self._next_id] = piece
            self._next_id += 1
        return self._ids[piece]

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        if text in ("system\n", "user\n", "model\n", "thought\n", "\n"):
            return [self._intern(text)]
        return [self._intern("c:" + ch) for ch in text]

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        piece = self._pieces.get(int(token_id), "")
        if piece.startswith("c:"):
            return piece[2:]
        return piece if special else ""

    def reset(self) -> None:
        super().reset()
        self._logits = None

    def rollback(self, pos: int) -> None:
        super().rollback(pos)
        self._logits = None

    def _set_logits(self, preferred: int) -> None:
        logits = np.full(self.vocab_size, -50.0, dtype=np.float32)
        logits[int(preferred)] = 50.0
        self._logits = logits

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        n = super().decode_tokens(tokens, compute_last_logits=False)
        self._logits = None
        if tokens and compute_last_logits:
            self._set_logits(self.generation.popleft() if self.generation else TURN_END)
        return n

    def get_last_logits(self) -> np.ndarray:
        if self._logits is None:
            raise RuntimeError("no active logits")
        return self._logits.copy()

    def say(self, text: str) -> None:
        self.generation.extend(self.tokenize(text) + [TURN_END])


def _bc_probe(tmp_path: Path, name: str = "bc-bundle", with_head: bool = True) -> OptionCProbe:
    members = [constant_bc_member()] if with_head else None
    bundle = write_bundle(
        tmp_path / name,
        members,
        backchannel_calibration={
            "threshold": 0.5,
            "ema_alpha": 1.0,
            "min_speech_ticks": 1,
            "cooldown_ticks": 3,
            "confirm_ticks": 1,
        },
    )
    return OptionCProbe(bundle)


def _server(
    tmp_path: Path,
    *,
    with_head: bool = True,
    enabled: bool = True,
    wav_dir: Path | None = None,
    guard_cfg: GuardConfig | None = None,
    stream_reply: bool = True,
):
    engine = ServerBcEngine()
    probe = _bc_probe(tmp_path, with_head=with_head)
    cfg = SessionConfig(**probe.session_config_overrides())
    cfg.temperature = 0.0
    app = create_app(
        engine,
        session_cfg=cfg,
        probe=probe,
        guard_cfg=guard_cfg or GuardConfig(silence_ticks=0, max_listen_seconds=0.0),
        stream_reply=stream_reply,
        tts_url=None,
        backchannel_enabled=enabled,
        backchannel_mode="static",
        backchannel_wav_dir=wav_dir,
    )
    return app, TestClient(app), engine


def _assert_no_backchannel_before(ws, send_chunk: bytes, first_seen: list[dict] | None = None) -> list[dict]:
    """Send one more tick and fail if a backchannel event precedes its decision."""
    ws.send_bytes(send_chunk)
    seen: list[dict] = list(first_seen or [])
    _until(ws, "decision", seen)
    assert not [m for m in seen if m["type"] == "backchannel"]
    return seen


def test_listening_backchannel_is_sent_without_interfering_with_reply_fsm(tmp_path: Path) -> None:
    app, client, engine = _server(tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        ws.send_bytes(_listen_chunk())
        seen: list[dict] = []
        bc = _until(ws, "backchannel", seen)
        assert bc["text"] == "うん"
        assert 0.99 < bc["prob"] <= 1.0
        assert seen[0]["type"] == "decision"
        assert seen[0]["backchannel"] is True
        assert seen[0]["backchannel_prob"] == bc["prob"]
        assert "reply.start" not in [m["type"] for m in seen]
        session = app.state.runtime.session
        assert session.playing is False

        engine.say("こんにちは。")
        ws.send_bytes(_speak_chunk())
        reply_seen: list[dict] = []
        _until(ws, "reply.done", reply_seen)
        assert reply_seen[0]["type"] == "decision"
        assert reply_seen[0]["name"] == "ACT_SPEAK"
        types = [m["type"] for m in reply_seen]
        assert "reply.start" in types
        assert "backchannel" not in types
        assert session.playing is True


def test_playing_and_yield_ticks_never_emit_backchannel(tmp_path: Path) -> None:
    app, client, _engine = _server(tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        ws.send_json({"type": "playback.started", "playback_id": "p1", "text": "テスト", "userText": "ユーザー"})
        assert _until(ws, "playback.accepted")["playback_id"] == "p1"
        assert app.state.runtime.session.playing is True

        ws.send_bytes(_listen_chunk())
        first_seen: list[dict] = []
        _until(ws, "decision", first_seen)
        _assert_no_backchannel_before(ws, _listen_chunk(), first_seen)

        ws.send_bytes(_speak_chunk())  # ACT_YIELD for the playing head
        yield_seen: list[dict] = []
        yielded = _until(ws, "yield", yield_seen)
        assert yielded["reason"] == "playing_barge_in"
        assert not [m for m in yield_seen if m["type"] == "backchannel"]


def test_held_muted_dropped_and_idle_ticks_never_emit_backchannel(tmp_path: Path) -> None:
    guard = GuardConfig(silence_ticks=0, max_listen_seconds=0.0, hold_speak_on_voice=True)
    app, client, _engine = _server(tmp_path / "held", guard_cfg=guard)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        ws.send_bytes(_speak_chunk())
        first_seen: list[dict] = []
        held_decision = _until(ws, "decision", first_seen)
        assert held_decision["name"] == "ACT_LISTEN"
        _assert_no_backchannel_before(ws, _silent_chunk(), first_seen)
    with client:
        assert client.get("/health").json()["guard_counts"].get("speak_hold") == 1

    app, client, _engine = _server(tmp_path / "muted")
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        ws.send_bytes(_silent_chunk())
        silent_seen: list[dict] = []
        first = _until(ws, "decision", silent_seen)
        assert first["dropped_idle"] is True
        assert not [m for m in silent_seen if m["type"] == "backchannel"]

        ws.send_bytes(_silent_chunk())
        _until(ws, "decision")
        ws.send_bytes(_quiet_listen_chunk())
        muted_seen: list[dict] = []
        muted = _until(ws, "decision", muted_seen)
        assert muted["name"] == "ACT_IDLE"
        assert muted["dropped_idle"] is True
        _assert_no_backchannel_before(ws, _silent_chunk(), muted_seen)
    with client:
        health = client.get("/health").json()
        assert health["guard_counts"].get("pre_speech_silence") == 1


def test_plain_probe_and_disabled_flag_keep_backward_compatible_behavior(tmp_path: Path) -> None:
    app, client, _engine = _server(tmp_path / "plain", with_head=False)
    with client, client.websocket_connect("/v1/duplex") as ws:
        health = client.get("/health").json()
        assert health["backchannel_enabled"] is False
        assert health["backchannel_audio_count"] == 0
        _start(ws)
        ws.send_bytes(_listen_chunk())
        first_seen: list[dict] = []
        decision = _until(ws, "decision", first_seen)
        assert decision["backchannel"] is False
        _assert_no_backchannel_before(ws, _listen_chunk(), first_seen)

    app, client, _engine = _server(tmp_path / "disabled", enabled=False)
    with client, client.websocket_connect("/v1/duplex") as ws:
        assert client.get("/health").json()["backchannel_enabled"] is False
        _start(ws)
        ws.send_bytes(_listen_chunk())
        first_seen: list[dict] = []
        decision = _until(ws, "decision", first_seen)
        assert decision["backchannel"] is True  # the probe fired; only emission is disabled
        _assert_no_backchannel_before(ws, _listen_chunk(), first_seen)


def test_prerecorded_backchannel_wav_endpoint_and_path_safety(tmp_path: Path) -> None:
    wav_dir = tmp_path / "bc-wavs"
    wav_dir.mkdir()
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(32)
    (wav_dir / "nod.wav").write_bytes(wav_bytes)
    (wav_dir / "ignore.txt").write_text("not audio", encoding="utf-8")
    app, client, _engine = _server(tmp_path / "wav-app", wav_dir=wav_dir)

    with client, client.websocket_connect("/v1/duplex") as ws:
        health = client.get("/health").json()
        assert health["backchannel_enabled"] is True
        assert health["backchannel_audio_count"] == 1
        _start(ws)
        ws.send_bytes(_listen_chunk())
        seen: list[dict] = []
        bc = _until(ws, "backchannel", seen)
        assert bc["audio_url"] == "/v1/backchannel/nod.wav"

    with client:
        got = client.get("/v1/backchannel/nod.wav")
        assert got.status_code == 200
        assert got.content == wav_bytes
        assert client.get("/v1/backchannel/ignore.txt").status_code == 404
        assert client.get("/v1/backchannel/../secret.wav").status_code == 404
        assert client.get("/v1/backchannel/%2E%2E%2Fsecret.wav").status_code == 404
        assert client.get("/v1/backchannel/sub%2Fsecret.wav").status_code == 404


def test_server_ast_never_writes_session_private_state_or_fsm_latches() -> None:
    path = ROOT / "src" / "tofu_duplex" / "server.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[str] = []

    def is_session_expr(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id == "session"
        return isinstance(node, ast.Attribute) and node.attr == "session"

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and is_session_expr(node.value) and node.attr.startswith("_"):
            violations.append(f"{path}:{node.lineno}: private session access .{node.attr}")
        assigned: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            assigned.extend(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            assigned.append(node.target)
        for target in assigned:
            for part in ast.walk(target):
                if (
                    isinstance(part, ast.Attribute)
                    and is_session_expr(part.value)
                    and part.attr in ("playing", "speech_seen_in_span")
                ):
                    violations.append(f"{path}:{part.lineno}: direct FSM latch assignment .{part.attr}")
    assert violations == []
