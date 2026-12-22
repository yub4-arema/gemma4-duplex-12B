"""Deterministic tests for silence-triggered continuation and initiative replies."""

from __future__ import annotations

from collections import deque
import math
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

from test_backchannel_head import FakeBcEngine, tone
from test_server_backchannel import ServerBcEngine, _bc_probe, _pcm_bytes, _silent_chunk, _speak_chunk, _start, _until
from tofu_duplex.proactive import (
    CONTINUATION_SYSTEM,
    INITIATIVE_SYSTEM,
    ProactiveConfig,
    ProactiveController,
)
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, EVT_LISTENING, TURN_END, HistoryTurn
from tofu_duplex.server import GuardConfig, build_proactive_config, create_app, parse_args
from tofu_duplex.session import DuplexSession, SessionConfig


class ProactiveEngine(ServerBcEngine):
    """Server fake whose YES/NO judge logits and reply tokens are both scripted."""

    def __init__(self) -> None:
        super().__init__()
        self.yes_id = self._intern("YES")
        self.no_id = self._intern("NO")
        self.judge_diffs: deque[float] = deque()
        self.judge_calls = 0
        self._judge_armed = False

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        if text == "YES":
            return [self.yes_id]
        if text == "NO":
            return [self.no_id]
        if text in (CONTINUATION_SYSTEM, INITIATIVE_SYSTEM):
            self._judge_armed = True
        return super().tokenize(text, add_special=add_special, parse_special=parse_special)

    def _set_judge_logits(self, diff: float) -> None:
        logits = np.full(self.vocab_size, -50.0, dtype=np.float32)
        logits[self.no_id] = 0.0
        logits[self.yes_id] = diff
        self._logits = logits

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        n = FakeBcEngine.decode_tokens(self, tokens, compute_last_logits=False)
        self._logits = None
        if tokens and compute_last_logits:
            if self._judge_armed:
                self._judge_armed = False
                self.judge_calls += 1
                diff = self.judge_diffs.popleft() if self.judge_diffs else -20.0
                self._set_judge_logits(float(diff))
            else:
                self._set_logits(self.generation.popleft() if self.generation else TURN_END)
        return n


def _idle_chunk() -> bytes:
    return _silent_chunk()


def _fast_cfg(**overrides) -> ProactiveConfig:
    values = {
        "continuation_enabled": True,
        "continuation_silence_ticks": 3,
        "continuation_threshold": 0.5,
        "initiative_enabled": True,
        "initiative_silence_ticks": 3,
        "initiative_threshold": 0.5,
        "initiative_cooldown_ticks": 5,
        "max_history_turns": 3,
        # Why 0 (unlimited): these tests drive repeated initiatives and cooldown expiry
        # without user speech; the production cap of 1 would mask what they verify.
        "max_consecutive_initiatives": 0,
    }
    values.update(overrides)
    return ProactiveConfig(**values)


def _server(tmp_path: Path, proactive_cfg: ProactiveConfig):
    engine = ProactiveEngine()
    probe = _bc_probe(tmp_path / "probe")
    cfg = SessionConfig(**probe.session_config_overrides())
    cfg.temperature = 0.0
    app = create_app(
        engine,
        session_cfg=cfg,
        probe=probe,
        guard_cfg=GuardConfig(silence_ticks=0, max_listen_seconds=0.0),
        stream_reply=True,
        tts_url=None,
        proactive_cfg=proactive_cfg,
    )
    return app, TestClient(app), engine


def _drive_idle(ws, ticks: int) -> list[dict]:
    """Step exactly `ticks` idle ticks, reading any proactive events before each decision."""
    seen: list[dict] = []
    for _ in range(ticks):
        ws.send_bytes(_idle_chunk())
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg["type"] == "decision":
                break
    return seen


def _take_or_wait(ws, seen: list[dict], kind: str) -> dict:
    for msg in seen:
        if msg["type"] == kind:
            return msg
    return _until(ws, kind, seen)


def _generate_reply(ws, engine: ProactiveEngine, text: str) -> tuple[dict, dict, list[dict]]:
    engine.say(text)
    ws.send_bytes(_speak_chunk())
    seen: list[dict] = []
    start = _until(ws, "reply.start", seen)
    done = _until(ws, "reply.done", seen)
    return start, done, seen


def _stop_playback(ws, playback_id: str, spoken: str, *, triggered: bool = False) -> None:
    ws.send_json(
        {
            "type": "playback.stopped",
            "playback_id": playback_id,
            "spokenPrefix": spoken,
            "triggeredByYield": triggered,
        }
    )
    _until(ws, "listening.resumed")


def test_controller_state_space_exact_triggers_cancellation_and_cooldown() -> None:
    cfg = _fast_cfg(continuation_silence_ticks=4, initiative_silence_ticks=3, initiative_cooldown_ticks=3)
    ctl = ProactiveController(cfg)
    ctl.on_playback_stopped(triggered_by_yield=True, interrupted=False, has_history=False)
    assert [ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=False) for _ in range(200)] == [None] * 200

    ctl = ProactiveController(cfg)
    ctl.on_playback_stopped(triggered_by_yield=True, interrupted=False, has_history=True)
    got = [ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=True) for _ in range(6)]
    assert got == [None, None, None, "continuation", None, None]

    ctl = ProactiveController(cfg)
    ctl.on_playback_stopped(triggered_by_yield=True, interrupted=False, has_history=True)
    assert ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=True) is None
    assert ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=True, has_history=True) is None
    assert [ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=True) for _ in range(10)] == [None] * 10

    ctl = ProactiveController(cfg)
    ctl.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)
    got = [ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=True) for _ in range(5)]
    assert got == [None, None, "initiative", None, None]

    ctl.on_proactive_fired("initiative")
    ctl.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)
    got = [ctl.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=True) for _ in range(3)]
    assert got == [None, None, "initiative"]


def _make_session(tmp_path: Path) -> tuple[DuplexSession, ProactiveEngine]:
    engine = ProactiveEngine()
    probe = _bc_probe(tmp_path / "session-probe")
    cfg = SessionConfig(**probe.session_config_overrides())
    cfg.temperature = 0.0
    sess = DuplexSession(engine, system_text="固定", history=[], cfg=cfg, seed=1, probe=probe)
    sess.start(playing=False)
    return sess, engine


def test_score_binary_judge_probability_and_live_kv_restoration(tmp_path: Path) -> None:
    sess, engine = _make_session(tmp_path)
    engine.say("前の返事です。")
    speak_out = sess.step_audio(tone(ACT_SPEAK), auto=True)
    assert speak_out is not None and speak_out.decision == ACT_SPEAK
    first_reply = sess.generate_reply()
    sess.enter_playing(
        user_turn_text=None,
        user_audio_n_tokens=speak_out.audio_tokens_in_turn,
        ai_text=first_reply.text,
    )
    sess.transition_playing_to_listening(first_reply.text, triggered_by_yield=False)
    assert len(sess.history) == 1

    out = sess.step_audio(tone(ACT_LISTEN), auto=True)
    assert out is not None and out.decision == ACT_LISTEN
    before = {
        "history": list(sess.history),
        "playing": sess.playing,
        "speech_seen": sess.speech_seen_in_span,
        "in_audio_span": engine.in_audio_span,
        "listening": sess.listening_pcm().copy(),
        "trace": sess.trace_tokens(),
        "cur_pos": engine.cur_pos,
    }

    engine.judge_diffs.append(2.0)
    prob = sess.score_binary_judge(CONTINUATION_SYSTEM, "続けますか？")
    assert prob == pytest.approx(1.0 / (1.0 + math.exp(-2.0)), rel=1e-6)

    assert list(sess.history) == before["history"]
    assert sess.playing == before["playing"]
    assert sess.speech_seen_in_span == before["speech_seen"]
    assert engine.in_audio_span == before["in_audio_span"]
    np.testing.assert_array_equal(sess.listening_pcm(), before["listening"])
    assert sess.trace_tokens() == before["trace"]
    assert engine.cur_pos == before["cur_pos"]

    engine.judge_diffs.append(float("nan"))
    assert sess.score_binary_judge(CONTINUATION_SYSTEM, "続けますか？") == 0.0
    assert engine.judge_calls == 2
    assert sess.trace_tokens() == before["trace"]
    assert engine.cur_pos == before["cur_pos"]


def test_recent_dialogue_turns_keeps_ai_text_when_user_audio_has_no_transcript(tmp_path: Path) -> None:
    sess, _engine = _make_session(tmp_path)
    sess.history = [
        HistoryTurn(user_text=None, user_audio_n_tokens=6, ai_text="AI の返事", evt_id=EVT_LISTENING),
        HistoryTurn(user_text="テキスト", ai_text="", evt_id=EVT_LISTENING),
    ]
    turns = sess.recent_dialogue_turns(3)
    assert len(turns) == 2
    assert turns[0].ai_text == "AI の返事"
    assert turns[0].user_text == "（ユーザー音声）"
    assert turns[1].user_text == "テキスト"


def test_websocket_continuation_yes_generates_reasoned_reply_and_history(tmp_path: Path) -> None:
    cfg = _fast_cfg(initiative_enabled=False)
    app, client, engine = _server(tmp_path / "cont-yes", cfg)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        start, _done, _seen = _generate_reply(ws, engine, "最初の説明です。")
        # A speech-driven yield is claimed by the existing yield-followup FSM; this continuation
        # path covers a truncated playback that leaves no carried user speech.
        _stop_playback(ws, start["playback_id"], "最初の", triggered=False)

        engine.judge_diffs.append(8.0)
        engine.say("続きの説明です。")
        seen = _drive_idle(ws, 3)
        cont_start = _until(ws, "reply.start", seen)
        assert cont_start["reason"] == "continuation"
        cont_done = _take_or_wait(ws, seen, "reply.done")
        assert cont_done["reason"] == "continuation"
        assert cont_done["text"] == "続きの説明です。"
        types = [m["type"] for m in seen]
        assert "reply.delta" in types
        assert "clause" in types
        assert app.state.runtime.session.playing is True

        _stop_playback(ws, cont_start["playback_id"], "続きの説明です。", triggered=False)
        last = app.state.runtime.session.history[-1]
        assert last.user_text == "（続き）"
        assert last.ai_text == "続きの説明です。"
        assert engine.judge_calls == 1


def test_websocket_continuation_no_is_suppressed(tmp_path: Path) -> None:
    cfg = _fast_cfg(initiative_enabled=False)
    app, client, engine = _server(tmp_path / "cont-no", cfg)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        start, _done, _seen = _generate_reply(ws, engine, "完結した返事です。")
        _stop_playback(ws, start["playback_id"], "完結した", triggered=False)

        engine.judge_diffs.append(-8.0)
        seen = _drive_idle(ws, 4)
        assert not [m for m in seen if m["type"] == "reply.start"]
        assert app.state.runtime.session.playing is False
        assert engine.judge_calls == 1


@pytest.mark.parametrize("scripted", [None, "[skip]"])
def test_websocket_empty_or_skipped_proactive_reply_returns_to_listening(tmp_path: Path, scripted: str | None) -> None:
    cfg = _fast_cfg(initiative_enabled=False)
    app, client, engine = _server(tmp_path / ("empty-reply" if scripted is None else "skip-reply"), cfg)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        start, _done, _seen = _generate_reply(ws, engine, "途中の返事です。")
        _stop_playback(ws, start["playback_id"], "途中", triggered=False)
        history_before = list(app.state.runtime.session.history)

        engine.judge_diffs.append(8.0)
        if scripted is not None:
            engine.say(scripted)
        seen = _drive_idle(ws, 3)
        cont_start = _until(ws, "reply.start", seen)
        assert cont_start["reason"] == "continuation"
        cont_done = _take_or_wait(ws, seen, "reply.done")
        assert cont_done["text"] == (scripted or "")
        assert app.state.runtime.session.playing is False
        history_after = list(app.state.runtime.session.history)
        assert len(history_after) == len(history_before)
        assert history_after == history_before

        ws.send_bytes(_idle_chunk())
        followup_seen: list[dict] = []
        decision = _until(ws, "decision", followup_seen)
        assert decision["type"] == "decision"
        assert app.state.runtime.session.playing is False


def test_websocket_initiative_yes_fires_once_and_cooldown_blocks_immediate_repeat(tmp_path: Path) -> None:
    cfg = _fast_cfg(continuation_enabled=False, initiative_cooldown_ticks=5)
    app, client, engine = _server(tmp_path / "init-yes", cfg)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        text = "最初の返事です。"
        start, _done, _seen = _generate_reply(ws, engine, text)
        _stop_playback(ws, start["playback_id"], text, triggered=False)

        engine.judge_diffs.append(8.0)
        engine.say("少し考えますか。")
        seen = _drive_idle(ws, 3)
        init_start = _until(ws, "reply.start", seen)
        starts = [init_start]
        assert init_start["reason"] == "initiative"
        init_done = _take_or_wait(ws, seen, "reply.done")
        assert init_done["reason"] == "initiative"
        assert engine.judge_calls == 1

        init_text = init_done["text"]
        _stop_playback(ws, starts[0]["playback_id"], init_text, triggered=False)
        engine.judge_diffs.append(8.0)
        engine.say("もう一度話しかけます。")
        seen2 = _drive_idle(ws, 4)
        assert not [m for m in seen2 if m["type"] == "reply.start"]
        assert engine.judge_calls == 1


def test_websocket_empty_history_never_judges_or_replies_on_noiseless_idle(tmp_path: Path) -> None:
    cfg = _fast_cfg()
    _app, client, engine = _server(tmp_path / "empty", cfg)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        seen = _drive_idle(ws, 40)
        assert not [m for m in seen if m["type"] == "reply.start"]
        assert engine.judge_calls == 0


def test_proactive_cli_conversion_and_health_flags(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--model",
            "model.gguf",
            "--mmproj",
            "mmproj.gguf",
            "--no-continuation",
            "--continuation-silence",
            "1.2",
            "--continuation-threshold",
            "0.2",
            "--no-initiative",
            "--initiative-silence",
            "4.8",
            "--initiative-threshold",
            "0.3",
        ]
    )
    cfg = build_proactive_config(args)
    assert cfg.continuation_enabled is False
    assert cfg.continuation_silence_ticks == 5
    assert cfg.continuation_threshold == pytest.approx(0.2)
    assert cfg.initiative_enabled is False
    assert cfg.initiative_silence_ticks == 20
    assert cfg.initiative_threshold == pytest.approx(0.3)

    app, client, _engine = _server(tmp_path / "flags", cfg)
    with client:
        health = client.get("/health").json()
        assert health["continuation_enabled"] is False
        assert health["initiative_enabled"] is False
