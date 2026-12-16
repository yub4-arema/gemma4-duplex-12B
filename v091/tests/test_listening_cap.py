"""The live-span cap forgets the oldest audio; it never answers, drops or ends anything.

`DuplexSession.forget_oldest_span_audio(keep_frames)` (listening and playback alike) and the server's `LimitConfig` (v091/AGENTS.md
rule 4: a full context is a resource limit, and no reason to speak). Everything is judged from public
state: the decision stream, `listening_pcm()`, the strict fake's KV and the history.
"""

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
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    TURN_END,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

FRAMES = 2  # frames per tick in the session-level tests


def _session(**cfg: object) -> tuple[StrictKVEngine, DuplexSession]:
    engine = StrictKVEngine(max_audio_span_tokens=500)
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0, **cfg))
    session.start()
    return engine, session


def _tick(engine: StrictKVEngine, session: DuplexSession, act: int, n: int):
    engine.decisions.append(act)
    res = session.step_audio(pcm_tick(n, FRAMES))
    assert res is not None
    return res


def _consistent(engine: StrictKVEngine, session: DuplexSession, live_frames: int | None = None) -> None:
    assert engine.violations == [] and engine.literal_pad_decodes == 0
    assert engine.cur_pos == len(engine.slots)
    assert session.trace_tokens() == engine.expected_trace()
    live = engine.audio_blocks()[-1]
    assert session.playing or len(live) == session.listening_pcm().size // AUDIO_FRAME_SAMPLES
    if live_frames is not None:
        assert len(live) == live_frames


def _listen(engine: StrictKVEngine, session: DuplexSession, ticks: int, start: int = 1) -> None:
    for i in range(ticks):
        assert _tick(engine, session, ACT_LISTEN, start + i).decision == ACT_LISTEN


def test_forgetting_during_playback_keeps_the_newest_audio_and_shifts_the_onset() -> None:
    engine, session = _session(speech_onset_confirm_ticks=1, yield_confirm_ticks=1, playing_carryover_preroll_frames=0)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    for i, act in enumerate((ACT_IDLE, ACT_IDLE, ACT_LISTEN, ACT_LISTEN)):
        _tick(engine, session, act, i + 1)  # onset of the speech: frame 4
    assert session.forget_oldest_span_audio(4) is True
    assert session.playing and len(engine.audio_blocks()[-1]) == 4
    assert session.live_span_seconds() == pytest.approx(4 * AUDIO_FRAME_SAMPLES / 16000.0)
    assert engine.violations == [] and session.trace_tokens() == engine.expected_trace()
    assert _tick(engine, session, ACT_YIELD, 9).decision == ACT_YIELD
    # the speech began at frame 4 of 8; 4 frames were forgotten, so it begins at frame 0 of 4: all 6 are carried
    assert session.transition_playing_to_listening(spoken_prefix="よ", triggered_by_yield=True) == 6
    _consistent(engine, session)


def test_forgetting_waits_for_the_stop_after_a_yield() -> None:
    engine, session = _session(yield_confirm_ticks=1)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    for i in range(3):
        _tick(engine, session, ACT_LISTEN, i + 1)
    assert _tick(engine, session, ACT_YIELD, 9).decision == ACT_YIELD
    assert session.forget_oldest_span_audio(1) is False  # the stop is being confirmed: nothing moves


@pytest.mark.parametrize("extra", (0, 1))
def test_forgetting_a_span_that_is_not_longer_than_the_keep_does_nothing(extra: int) -> None:
    engine, session = _session()
    _listen(engine, session, 3)
    n = session.listening_pcm().size // AUDIO_FRAME_SAMPLES
    slots, pcm = list(engine.slots), session.listening_pcm().copy()
    assert session.forget_oldest_span_audio(n + extra) is False
    assert list(engine.slots) == slots and np.array_equal(session.listening_pcm(), pcm)
    _consistent(engine, session)


def test_forgetting_before_a_span_is_open_does_nothing() -> None:
    engine, session = _session()
    _listen(engine, session, 3)
    engine.decisions.append(ACT_SPEAK)
    assert session.step_audio(pcm_tick(9, FRAMES)).decision == ACT_SPEAK  # sealed for the reply, span closed
    assert session.forget_oldest_span_audio(1) is False


@pytest.mark.parametrize("keep", (0, 1, 4, 7))
def test_forgetting_keeps_only_the_newest_audio_and_every_mirror_agrees(keep: int) -> None:
    engine, session = _session(speech_onset_confirm_ticks=1)
    _listen(engine, session, 6)
    old = session.listening_pcm().copy()
    old_blocks = [bytes(b) for b in engine.audio_blocks()[-1]]
    assert session.speech_seen_in_span is True
    assert session.forget_oldest_span_audio(keep) is True
    newest = old[len(old) - keep * AUDIO_FRAME_SAMPLES :] if keep else old[:0]
    assert np.array_equal(session.listening_pcm(), newest), "what stays must be the newest audio, unchanged"
    assert [bytes(b) for b in engine.audio_blocks()[-1]] == old_blocks[len(old_blocks) - keep :]
    assert session.speech_seen_in_span is True and not session.playing
    assert len(session.history) == 0
    _consistent(engine, session, live_frames=keep)
    # audio_tokens_in_turn counts what the open span holds now: the kept frames plus the next tick
    assert _tick(engine, session, ACT_LISTEN, 20).audio_tokens_in_turn == keep + FRAMES
    _consistent(engine, session, live_frames=keep + FRAMES)


def test_without_a_probe_forgetting_keeps_the_latch() -> None:
    engine, session = _session(speech_onset_confirm_ticks=1)
    _listen(engine, session, 6)
    assert session.speech_seen_in_span is True
    assert session.forget_oldest_span_audio(2) is True
    assert session.speech_seen_in_span is True  # control-token mode has no head to ask again
    _consistent(engine, session)


def test_forgetting_keeps_the_yield_followup_restriction() -> None:
    engine, session = _session(speech_onset_confirm_ticks=1, yield_confirm_ticks=1)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    assert _tick(engine, session, ACT_YIELD, 1).decision == ACT_YIELD
    session.transition_playing_to_listening(spoken_prefix="よ", triggered_by_yield=True)
    _listen(engine, session, 4, start=5)
    n = session.listening_pcm().size // AUDIO_FRAME_SAMPLES
    assert session.forget_oldest_span_audio(max(1, n - 2)) is True
    assert session.speech_seen_in_span is True
    _consistent(engine, session)


@pytest.mark.parametrize("idles", (0, 5, 50))
def test_after_forgetting_the_session_still_answers_when_the_model_says_speak(idles: int) -> None:
    engine, session = _session(speech_onset_confirm_ticks=1)
    _listen(engine, session, 8)
    assert session.forget_oldest_span_audio(3) is True
    for i in range(idles):
        res = _tick(engine, session, ACT_IDLE, 40 + i)
        assert res.decision == ACT_LISTEN and not res.dropped_idle  # idle after speech never answers
    engine.decisions.append(ACT_SPEAK)
    res = session.step_audio(pcm_tick(99, FRAMES))
    assert res is not None and res.decision == ACT_SPEAK
    assert res.audio_tokens_in_turn == 3 + idles * FRAMES + FRAMES
    engine.generation.extend([engine.tokenize(c)[0] for c in "はい。"] + [TURN_END])
    reply = session.generate_reply().text
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=res.audio_tokens_in_turn, ai_text=reply)
    assert session.playing and [t.ai_text for t in session.history] == [reply]
    assert len(engine.audio_blocks()) == 2  # the answered turn and the playback span
    assert len(engine.audio_blocks()[0]) == res.audio_tokens_in_turn
    _consistent(engine, session)


def test_forgetting_twice_in_a_row_is_stable() -> None:
    engine, session = _session(speech_onset_confirm_ticks=1)
    _listen(engine, session, 10)
    assert session.forget_oldest_span_audio(6) is True
    assert session.forget_oldest_span_audio(6) is False
    assert session.forget_oldest_span_audio(2) is True
    _consistent(engine, session, live_frames=2)


# --------------------------------------------------------------------------- the server's cap
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from test_server_runtime import FRAMES_PER_STEP, _ServerEngine, _step, _until  # noqa: E402
from tofu_duplex.server import LimitConfig, create_app  # noqa: E402


def _capped_app(engine: _ServerEngine, max_s: float):
    app = create_app(
        engine,
        session_cfg=SessionConfig(temperature=0.0, speech_onset_confirm_ticks=1),
        limits=LimitConfig(max_listen_seconds=max_s),
    )
    return app, TestClient(app)


def test_a_span_over_the_cap_forgets_old_audio_and_keeps_listening_until_the_model_speaks() -> None:
    engine = _ServerEngine()
    app, client = _capped_app(engine, max_s=2.4)  # 10 ticks, keeps two thirds
    with client, client.websocket_connect("/v1/duplex") as ws:
        decisions = []
        for i in range(40):
            engine.decisions.append(ACT_LISTEN if i % 3 else ACT_IDLE)
            ws.send_bytes(_step(i + 1))
            decisions.append(_until(ws, "decision"))
            assert len(engine.audio_blocks()[-1]) <= (10 + 1) * FRAMES_PER_STEP  # the cap holds
        assert ACT_SPEAK not in [d["decision"] for d in decisions], "the cap answered"
        assert all(not d["dropped_idle"] for d in decisions[1:]) and not app.state.runtime.session.playing
        runtime = app.state.runtime
        assert runtime.limit_counts["span_cap"] >= 3
        assert client.get("/health").json()["limit_counts"]["span_cap"] == runtime.limit_counts["span_cap"]
        assert runtime.session.speech_seen_in_span is True and not runtime.session.history
        assert engine.violations == [] and runtime.session.trace_tokens() == engine.expected_trace()
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(99))
        assert _until(ws, "decision")["decision"] == ACT_SPEAK
        _until(ws, "reply.done")
        assert len(runtime.session.history) == 1


def test_a_cap_of_zero_disables_forgetting() -> None:
    engine = _ServerEngine()
    app, client = _capped_app(engine, max_s=0.0)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in range(30):
            engine.decisions.append(ACT_LISTEN)
            ws.send_bytes(_step(i + 1))
            _until(ws, "decision")
        assert app.state.runtime.limit_counts["span_cap"] == 0
        assert len(engine.audio_blocks()[-1]) == 30 * FRAMES_PER_STEP


@pytest.mark.parametrize("cap", (0.48, 0.72, 0.96, 1.0, 1.7, 2.4, 4.8))
def test_a_rebuild_is_never_followed_by_another_on_the_next_tick(cap: float) -> None:
    engine = _ServerEngine()
    app, client = _capped_app(engine, max_s=cap)
    runtime = app.state.runtime
    with client, client.websocket_connect("/v1/duplex") as ws:
        rebuilt_at, last = [], 0
        for i in range(60):
            engine.decisions.append(ACT_LISTEN if i % 3 else ACT_IDLE)
            ws.send_bytes(_step(i + 1))
            _until(ws, "decision")
            if runtime.limit_counts["span_cap"] != last:
                last = runtime.limit_counts["span_cap"]
                rebuilt_at.append(i)
        assert len(rebuilt_at) >= 2
        assert all(b - a >= 2 for a, b in zip(rebuilt_at, rebuilt_at[1:])), rebuilt_at


def test_a_cap_of_one_tick_rebuilds_every_tick_but_keeps_every_mirror_agreeing() -> None:
    # nothing can be kept when the cap is a single tick, so each tick starts a new span; it must still decide and not grow
    engine = _ServerEngine()
    app, client = _capped_app(engine, max_s=0.24)
    runtime = app.state.runtime
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in range(12):
            engine.decisions.append(ACT_LISTEN if i % 3 else ACT_IDLE)
            ws.send_bytes(_step(i + 1))
            _until(ws, "decision")
            assert len(engine.audio_blocks()[-1]) <= 2 * FRAMES_PER_STEP
        assert runtime.limit_counts["span_cap"] >= 6


def test_the_cap_also_holds_a_playback_span_and_every_mirror_agrees() -> None:
    engine = _ServerEngine()
    app, client = _capped_app(engine, max_s=2.4)
    runtime = app.state.runtime
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        _until(ws, "reply.done")
        for i in range(40):
            engine.decisions.append(ACT_LISTEN if i % 2 else ACT_IDLE)
            ws.send_bytes(_step(10 + i))
            _until(ws, "decision")
            assert len(engine.audio_blocks()[-1]) <= (10 + 1) * FRAMES_PER_STEP
        assert runtime.limit_counts["span_cap"] >= 1 and runtime.session.playing
        assert len(runtime.session.history) == 1  # the reply is still the only turn
        assert engine.violations == [] and runtime.session.trace_tokens() == engine.expected_trace()


# --------------------------------------------------------------------------- with a probe: the latch is judged again
from option_c_fakes import OptionCEngine, level_pcm, readout_bundle  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402


@pytest.fixture(scope="module")
def readout(tmp_path_factory: pytest.TempPathFactory):
    return readout_bundle(tmp_path_factory.mktemp("readout"))


def _probe_session(bundle, **cfg: object) -> tuple[OptionCEngine, DuplexSession]:
    engine = OptionCEngine()
    probe = OptionCProbe(bundle)
    base = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0, **cfg})
    session = DuplexSession(engine, system_text="固定", cfg=base, probe=probe)
    session.start()
    return engine, session


def _ticks(session: DuplexSession, acts: list[int], start: int = 0) -> list:
    return [session.step_audio(level_pcm(a, start + i)) for i, a in enumerate(acts)]


def _span_frames(session: DuplexSession) -> int:
    return session.listening_pcm().size // AUDIO_FRAME_SAMPLES


def test_when_only_silence_is_left_the_latch_is_lost_and_the_next_idle_rewinds_the_span(readout) -> None:
    engine, session = _probe_session(readout, speech_onset_confirm_ticks=1)
    _ticks(session, [ACT_LISTEN] * 2 + [ACT_IDLE] * 6)
    assert session.speech_seen_in_span is True
    per_tick = _span_frames(session) // 8
    assert session.forget_oldest_span_audio(per_tick * 4) is True  # what stays is idle audio only
    assert session.speech_seen_in_span is False
    res = _ticks(session, [ACT_IDLE], 50)[0]
    assert res.decision == ACT_IDLE and res.dropped_idle  # no latch: the idle span is rewound
    assert session.forget_oldest_span_audio(per_tick * 4) is False  # and nothing is left to grow for ever
    assert engine.violations == [] and session.trace_tokens() == engine.expected_trace()


def test_when_speech_is_kept_the_latch_stays_and_idle_does_not_rewind(readout) -> None:
    engine, session = _probe_session(readout, speech_onset_confirm_ticks=1)
    _ticks(session, [ACT_IDLE] * 3 + [ACT_LISTEN] * 3 + [ACT_IDLE] * 2)
    per_tick = _span_frames(session) // 8
    assert session.forget_oldest_span_audio(per_tick * 5) is True  # keeps the speech
    assert session.speech_seen_in_span is True
    res = _ticks(session, [ACT_IDLE], 50)[0]
    assert res.decision == ACT_LISTEN and not res.dropped_idle
    assert engine.violations == [] and session.trace_tokens() == engine.expected_trace()


def test_a_forget_resets_the_speak_streak(readout) -> None:
    engine, session = _probe_session(readout, speech_onset_confirm_ticks=1, speak_confirm_ticks=2)
    _ticks(session, [ACT_LISTEN] * 3)
    assert _ticks(session, [ACT_SPEAK], 10)[0].decision == ACT_LISTEN  # first SPEAK: pending
    assert session.forget_oldest_span_audio(_span_frames(session) - 1) is True
    assert _ticks(session, [ACT_SPEAK], 11)[0].decision == ACT_LISTEN  # the streak restarted at 0
    assert _ticks(session, [ACT_SPEAK], 12)[0].decision == ACT_SPEAK


# --------------------------------------------------------------------------- the playback onset
def _playback(preroll: int = 0) -> tuple[StrictKVEngine, DuplexSession]:
    engine, session = _session(speech_onset_confirm_ticks=1, yield_confirm_ticks=1, playing_carryover_preroll_frames=preroll)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    return engine, session


@pytest.mark.parametrize("idles_after_yield", (0, 1, 5, 30))
def test_after_a_yield_the_carry_starts_at_the_interruption_and_not_at_an_earlier_backchannel(idles_after_yield: int) -> None:
    engine, session = _playback()
    for i, act in enumerate((ACT_LISTEN, ACT_LISTEN, ACT_IDLE, ACT_IDLE, ACT_LISTEN)):  # a backchannel, then the speech
        _tick(engine, session, act, i + 1)
    assert _tick(engine, session, ACT_YIELD, 9).decision == ACT_YIELD
    for i in range(idles_after_yield):
        _tick(engine, session, ACT_IDLE, 20 + i)
    # the interruption began at tick 5 and its YIELD tick followed: two ticks, plus any idles heard before the stop
    assert session.transition_playing_to_listening(spoken_prefix="よ", triggered_by_yield=True) == (2 + idles_after_yield) * FRAMES
    _consistent(engine, session)


def test_without_a_yield_an_ended_backchannel_is_not_carried() -> None:
    engine, session = _playback()
    for i, act in enumerate((ACT_LISTEN, ACT_LISTEN, ACT_IDLE, ACT_IDLE)):
        _tick(engine, session, act, i + 1)
    assert session.transition_playing_to_listening(spoken_prefix="よ", triggered_by_yield=False) == 0
    _consistent(engine, session)


def test_a_text_turn_in_between_keeps_the_onset_rule() -> None:
    engine, session = _playback()
    _tick(engine, session, ACT_LISTEN, 1)
    engine.generation.extend([engine.tokenize(c)[0] for c in "うん"] + [TURN_END])
    session.generate_text_turn("コメント")
    for i, act in enumerate((ACT_IDLE, ACT_LISTEN)):
        _tick(engine, session, act, 5 + i)
    assert _tick(engine, session, ACT_YIELD, 9).decision == ACT_YIELD
    # the backchannel before the text turn ended with the idle tick; only the last two ticks are the interruption
    assert session.transition_playing_to_listening(spoken_prefix="よ", triggered_by_yield=True) == 2 * FRAMES
    _consistent(engine, session)


# --------------------------------------------------------------------------- the history is not trimmed for a span that goes
def test_a_long_span_does_not_make_the_trim_drop_history() -> None:
    def answered(engine, session, n: int) -> None:
        _listen(engine, session, 2, start=n * 10)
        engine.decisions.append(ACT_SPEAK)
        res = session.step_audio(pcm_tick(n * 10 + 5, FRAMES))
        engine.generation.extend([engine.tokenize(c)[0] for c in "はい。"] + [TURN_END])
        reply = session.generate_reply().text
        session.enter_playing(user_turn_text=None, user_audio_n_tokens=res.audio_tokens_in_turn, ai_text=reply)
        session.transition_playing_to_listening(spoken_prefix=reply, triggered_by_yield=False)

    engine, session = _session(speech_onset_confirm_ticks=1)
    for n in range(4):
        answered(engine, session, n)
    base = engine.cur_pos
    assert len(session.history) == 4
    engine2, session2 = _session(speech_onset_confirm_ticks=1, ctx_soft_limit=base + 60, ctx_trim_target=base)
    for n in range(4):
        answered(engine2, session2, n)
    _listen(engine2, session2, 60, start=500)
    assert engine2.cur_pos > session2.cfg.ctx_soft_limit  # the long span alone is over the limit
    assert session2.forget_oldest_span_audio(4) is True
    assert len(session2.history) == 4, "the span being forgotten was counted when the history was trimmed"
    _consistent(engine2, session2)


def test_while_a_stop_is_awaited_the_cap_forgets_nothing_and_the_user_is_still_heard() -> None:
    engine = _ServerEngine()
    app, client = _capped_app(engine, max_s=0.24)
    runtime = app.state.runtime
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        _until(ws, "reply.done")
        engine.decisions.append(ACT_YIELD)
        ws.send_bytes(_step(2))
        _until(ws, "yield")
        assert runtime.session.playing and runtime.session.live_span_seconds() >= 0.24
        before = runtime.limit_counts["span_cap"]
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(3))  # the span of the playback is over the cap, but its stop is awaited
        assert _until(ws, "decision")["decision"] == ACT_LISTEN
        assert runtime.limit_counts["span_cap"] == before and engine.violations == []
