"""Small public-API paths of `DuplexSession`, the probe wrappers and the server's recovery messages that no
other test reached (found by `v091/scripts/check_test_guard.py`)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import StrictKVEngine, pcm_tick  # noqa: E402
from option_c_fakes import DIM, level_pcm, readout_bundle  # noqa: E402
from tofu_duplex.probe import LISTENING, PLAYING, OptionCProbe  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, AUDIO_FRAME_SAMPLES, TURN_END, HistoryTurn  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402


def _answered(**cfg: object) -> tuple[StrictKVEngine, DuplexSession, str]:
    """A session that has heard one utterance (3 frames) and answered it; now playing."""
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0, **cfg))
    session.start()
    engine.decisions.append(ACT_SPEAK)
    res = session.step_audio(pcm_tick(1, 3))
    assert res is not None and res.decision == ACT_SPEAK
    engine.generation.extend([engine.tokenize(c)[0] for c in "はい。"] + [TURN_END])
    reply = session.generate_reply().text
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=res.audio_tokens_in_turn, ai_text=reply)
    return engine, session, reply


# --------------------------------------------------------------------------- step / reply preconditions
def test_a_chunk_shorter_than_one_frame_is_held_back_and_changes_nothing() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定")
    session.start()
    slots = list(engine.slots)
    assert session.step_audio(np.zeros(AUDIO_FRAME_SAMPLES // 2, dtype=np.float32)) is None
    assert list(engine.slots) == slots


def test_stepping_audio_without_an_open_span_is_refused() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))  # SPEAK seals the span for the reply
    with pytest.raises(RuntimeError, match="closed"):
        session.step_audio(pcm_tick(2, 2))


def test_a_reply_cannot_be_generated_while_the_span_is_open() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定")
    session.start()
    with pytest.raises(RuntimeError, match="closed"):
        session.generate_reply()


# --------------------------------------------------------------------------- transcripts
def test_transcripts_are_remembered_without_changing_what_the_model_hears() -> None:
    _engine, session, _reply = _answered()
    turn_id = session.committed_turn_id
    assert turn_id is not None
    assert session.note_asr_text(turn_id + 99, "違う") is False
    assert session.text_history() == []  # an audio turn without a transcript has no text yet
    assert session.note_asr_text(turn_id, "こんにちは") is True
    assert [t.user_text for t in session.text_history()] == ["こんにちは"]
    assert session.history[-1].user_text is None  # the model still hears the audio


def test_a_transcript_can_replace_the_audio_of_that_turn_only_once_known() -> None:
    _engine, session, _reply = _answered()
    turn_id = session.committed_turn_id
    assert session.replace_user_audio_with_asr(turn_id + 99, "x") is False
    assert session.replace_user_audio_with_asr(turn_id, "こんにちは") is True
    assert session.history[-1].user_text == "こんにちは"
    assert session.replace_last_user_audio_with_asr("もう一度") is False  # no audio placeholder is left


def test_the_last_audio_turn_can_be_replaced_even_with_text_turns_after_it() -> None:
    _engine, session, _reply = _answered()
    session.history = [*session.history, HistoryTurn(user_text="テキスト", ai_text="返事")]
    assert session.replace_last_user_audio_with_asr("文字起こし") is True
    assert [t.user_text for t in session.history] == ["文字起こし", "テキスト"]


# --------------------------------------------------------------------------- amending a cut-off reply
def test_amending_a_reply_needs_something_spoken_and_a_reply_still_empty() -> None:
    engine, session, reply = _answered()
    assert session.amend_interrupted_reply("はい") is False  # still playing
    session.transition_playing_to_listening(spoken_prefix=reply, triggered_by_yield=False)
    assert session.amend_interrupted_reply("") is False  # nothing was heard
    assert session.amend_interrupted_reply("はい") is False  # the reply is already written down
    empty = DuplexSession(StrictKVEngine(), system_text="固定")
    empty.start()
    assert empty.amend_interrupted_reply("はい") is False  # no turn to amend


def test_amending_rebuilds_the_open_span_on_the_amended_history() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.history = [HistoryTurn(user_text="質問", ai_text="")]
    session.start()
    engine.decisions.append(ACT_LISTEN)
    session.step_audio(pcm_tick(1, 2))
    assert session.amend_interrupted_reply("こん") is True
    assert session.history[-1].ai_text == "こん"
    assert session.trace_tokens() == engine.expected_trace() and engine.violations == []
    assert len(engine.audio_blocks()[-1]) == 2  # the audio heard so far was put back


def test_amending_refuses_a_spoken_prefix_that_is_a_dodge() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.history = [HistoryTurn(user_text="質問", ai_text="")]
    session.start()
    assert session.amend_interrupted_reply("奇妙な音が聞こえますね") is False
    assert session.history[-1].ai_text == ""


# --------------------------------------------------------------------------- playback span fed from the start
def test_a_playback_can_start_with_the_audio_that_arrived_while_the_reply_was_written() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    engine.decisions.append(ACT_SPEAK)
    res = session.step_audio(pcm_tick(1, 3))
    engine.generation.extend([engine.tokenize(c)[0] for c in "はい。"] + [TURN_END])
    reply = session.generate_reply().text
    session.enter_playing(None, res.audio_tokens_in_turn, reply, initial_playing_pcm=pcm_tick(2, 4))
    assert session.playing and len(engine.audio_blocks()[-1]) == 4
    assert session.trace_tokens() == engine.expected_trace() and engine.violations == []
    session.enter_playing(None, 3, "もう一度", initial_playing_pcm=np.zeros(0, dtype=np.float32))  # empty: ignored
    assert session.trace_tokens() == engine.expected_trace()


# --------------------------------------------------------------------------- probe wrappers
def test_the_probe_wrappers_are_the_two_states_of_step(tmp_path: Path) -> None:
    probe = OptionCProbe(readout_bundle(tmp_path))
    frames = np.stack([np.full(DIM, 0.1, dtype=np.float32)] * 3)
    a = probe.step_listening(frames)
    probe.reset_state()
    assert a == probe.step(LISTENING, frames)
    b = probe.step_playing(frames)
    probe.reset_state()
    assert b == probe.step(PLAYING, frames)


def test_listening_levels_choose_the_answers_the_wrappers_report(tmp_path: Path) -> None:
    engine_module = pytest.importorskip("option_c_fakes")
    engine = engine_module.OptionCEngine()
    probe = OptionCProbe(readout_bundle(tmp_path))
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(**probe.session_config_overrides(), temperature=0.0), probe=probe)
    session.start()
    assert session.step_audio(level_pcm(ACT_IDLE)).raw_decision == ACT_IDLE


# --------------------------------------------------------------------------- server recovery messages
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_server_runtime import _app, _step, _until, _ServerEngine  # noqa: E402


class _Failing(_ServerEngine):
    """Raises on the next `fail` decodes, as llama.cpp does when a batch does not fit."""

    fail = 0
    fail_in_push = False

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        if self.fail and tokens and not self.fail_in_push:
            self.fail -= 1
            raise RuntimeError("decode failed")
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    def push_audio_pcm(self, pcm_f32, flush_pad: bool = False) -> int:
        if self.fail and self.fail_in_push:
            self.fail -= 1
            raise RuntimeError("push failed")
        return super().push_audio_pcm(pcm_f32, flush_pad=flush_pad)


def test_a_failed_step_rebuilds_the_session_and_tells_the_client() -> None:
    engine = _Failing()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        _until(ws, "decision")
        engine.fail, engine.fail_in_push = 1, True
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(2))
        assert _until(ws, "session.recovered")["during"] == "step"
        assert app.state.runtime.limit_counts["recovery"] == 1
        engine.decisions.clear()  # the failed step never reached its judgement
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(3))
        _until(ws, "reply.done")  # the connection survived and answers the next utterance


def test_a_judge_turn_that_fails_once_recovers_the_session_and_is_reported_on_the_wire() -> None:
    engine = _Failing()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.fail = 2  # the text turn and its one retry both fail
        engine.say("はい。")
        reply = client.post("/v1/judge", json={"user_text": "コメント"})
        assert reply.status_code == 200
        assert app.state.runtime.judge_recoveries == 1
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        assert _until(ws, "session.recovered")["during"] == "judge"
        assert app.state.runtime.judge_recoveries == 1


class _SpyProbe(OptionCProbe):
    """Remembers how many embedding frames each probe tick was given, per state."""

    def __init__(self, bundle: Path) -> None:
        super().__init__(bundle)
        self.heard: list[tuple[str, int]] = []

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        self.heard.append((state_name, len(emb_frames)))
        return super().step(state_name, emb_frames)


def test_the_audio_that_comes_with_a_playback_is_heard_by_the_probe_at_once(tmp_path: Path) -> None:
    from option_c_fakes import OptionCEngine  # noqa: PLC0415

    engine = OptionCEngine()
    probe = _SpyProbe(readout_bundle(tmp_path))
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(**probe.session_config_overrides(), temperature=0.0), probe=probe)
    session.start()
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    assert probe.heard == []  # nothing came with it: nothing to hear
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ", initial_playing_pcm=level_pcm(ACT_LISTEN, 1, n_frames=3))
    assert sum(n for state, n in probe.heard if state == PLAYING) == 3
    assert all(state == PLAYING for state, _ in probe.heard) and engine.violations == []
