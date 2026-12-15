"""Regressions for the guard and session boundary fixes B2 (threshold), B5 (SPEAK hold) and B7 (engine rollback).

The B1/B3/B6/B8 fixes are model-checked in `test_coupled_fsm.py`; this file pins the single-cause cases.
`work/diag_loop_212302/code_audit.md` has the real-log evidence for each.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import StrictKVEngine, pcm_tick  # noqa: E402
from option_c_fakes import DIM  # noqa: E402
from test_option_c_runtime import _real_engine  # noqa: E402
from test_server_runtime import FRAMES_PER_STEP, _ServerEngine, _bytes, _until  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    BOA_ID,
)
from tofu_duplex.server import STEP_SAMPLES, GuardConfig, ListeningGuard, create_app, parse_args  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

SILENCE = np.zeros(STEP_SAMPLES, dtype=np.float32)


def tone(dbfs: float, counter: int = 0) -> np.ndarray:
    """One 240 ms tick whose RMS is `dbfs`."""
    unit = pcm_tick(counter, FRAMES_PER_STEP)
    rms = float(np.sqrt(np.mean(np.square(unit, dtype=np.float64))))
    return (unit * (10.0 ** (dbfs / 20.0) / rms)).astype(np.float32)


def silent_flags(guard: ListeningGuard, levels: list[float]) -> list[bool]:
    return [guard.observe(tone(level, i)) for i, level in enumerate(levels)]


# ---------------------------------------------------------------------------
# B2. The silence threshold follows the room, not the speaker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", (-46.0, -42.0, -38.5))
def test_b2_quiet_speech_right_after_connecting_is_not_silence(level: float) -> None:
    """Fewer than 25 ticks seen: there is no floor yet, so only `silence_dbfs_min` (-48) separates them."""
    guard = ListeningGuard(GuardConfig())
    assert silent_flags(guard, [level] * 24) == [False] * 24
    assert guard.heard and guard.quiet_run == 0


@pytest.mark.parametrize("room", (-120.0, -60.0, -50.0))
def test_b2_a_quiet_room_is_silence_from_the_first_tick(room: float) -> None:
    guard = ListeningGuard(GuardConfig())
    assert silent_flags(guard, [room] * 40) == [True] * 40
    assert guard.quiet_run == 40 and not guard.heard


def test_b2_the_floor_is_the_quiet_end_of_the_window_not_its_median() -> None:
    """Speech filling most of the window used to drag a median threshold up to the speech itself."""
    guard = ListeningGuard(GuardConfig())
    room, speech = -55.0, -42.0
    flags = silent_flags(guard, [room] * 30 + [speech] * 50)
    assert flags[:30] == [True] * 30
    assert flags[30:] == [False] * 50, "quiet speech was called silence once it outnumbered the room"
    assert silent_flags(guard, [room] * 3) == [True] * 3


def test_b2_a_loud_room_raises_the_threshold_up_to_the_cap() -> None:
    guard = ListeningGuard(GuardConfig())
    flags = silent_flags(guard, [-44.0] * 40 + [-38.0, -30.0])
    assert flags[:24] == [False] * 24  # no floor yet: -44 is above the fixed -48 minimum
    assert flags[24:40] == [True] * 16  # then steady -44 dBFS is the room: floor + 6 dB lifts the threshold
    assert flags[40:] == [False, False]  # capped at silence_dbfs_max (-38): anything at or above is sound


def test_b2_heard_needs_two_voiced_ticks_and_is_forgotten_after_four_silent_ones() -> None:
    guard = ListeningGuard(GuardConfig())
    guard.decide(tone(-30.0, 1), playing=False, speech_seen=False, listening_seconds=0.0)
    assert guard.heard is False
    guard.decide(tone(-30.0, 2), playing=False, speech_seen=False, listening_seconds=0.0)
    assert guard.heard is True
    for i in range(3):
        guard.decide(SILENCE, playing=False, speech_seen=False, listening_seconds=0.0)
        assert guard.heard is True and not guard.silent_before_speech, f"forgot after {i + 1} silent ticks"
    guard.decide(SILENCE, playing=False, speech_seen=False, listening_seconds=0.0)
    assert guard.heard is False and guard.silent_before_speech


def test_b2_heard_is_kept_while_the_session_holds_the_latch() -> None:
    guard = ListeningGuard(GuardConfig(silence_ticks=0))
    for i in range(2):
        guard.decide(tone(-30.0, i), playing=False, speech_seen=False, listening_seconds=0.0)
    for _ in range(12):
        guard.decide(SILENCE, playing=False, speech_seen=True, listening_seconds=0.0)
    assert guard.heard is True and not guard.silent_before_speech


def test_b2_dropped_span_keeps_the_voiced_run_but_reset_and_pause_have_their_own_meaning() -> None:
    guard = ListeningGuard(GuardConfig())
    guard.decide(tone(-30.0, 1), playing=False, speech_seen=False, listening_seconds=0.0)
    guard.dropped_span()  # the tick that starts a speech is often the dropped one
    assert (guard.voiced_ticks, guard.silent_ticks) == (1, 0)
    guard.decide(tone(-30.0, 2), playing=False, speech_seen=False, listening_seconds=0.0)
    assert guard.heard is True
    guard.pause(keep_heard=False)  # carried PCM the session did not latch: a heard it never had must go
    assert (guard.heard, guard.voiced_ticks) == (False, 2)
    guard.pause()
    guard.observe(tone(-30.0, 3))
    assert guard.heard is True
    guard.pause()
    assert guard.heard is True  # carried speech the session did latch
    guard.reset()
    assert (guard.heard, guard.voiced_ticks, guard.silent_ticks) == (False, 0, 0)


def _server(onset: int = 1, **guard: object) -> tuple[_ServerEngine, object, TestClient]:
    engine = _ServerEngine()
    app = create_app(
        engine,
        session_cfg=SessionConfig(temperature=0.0, speech_onset_confirm_ticks=onset),
        guard_cfg=GuardConfig(**guard),
    )
    return engine, app, TestClient(app)


def _tick(ws, engine: _ServerEngine, act: int, pcm: np.ndarray) -> dict:
    engine.decisions.append(act)
    ws.send_bytes(_bytes(pcm))
    return _until(ws, "decision")


def _frame_levels(engine: _ServerEngine) -> list[float]:
    return [
        20.0 * float(np.log10(np.sqrt(np.mean(np.square(engine.pcm_by_slot[s], dtype=np.float64))) + 1e-12))
        for s in engine.audio_blocks()[-1]
    ]


def test_b2_the_tick_that_starts_a_quiet_speech_may_be_dropped_without_losing_the_utterance() -> None:
    """-42 dBFS speech whose first tick the probe called IDLE: `heard` must still arrive on the second tick."""
    engine, app, client = _server()
    with client, client.websocket_connect("/v1/duplex") as ws:
        session = app.state.runtime.session
        first = _tick(ws, engine, ACT_IDLE, tone(-42.0, 1))
        assert first["dropped_idle"] is True
        assert _tick(ws, engine, ACT_LISTEN, tone(-42.0, 2))["name"] == "ACT_LISTEN"
        for _ in range(3):  # a pause of 720 ms inside the sentence
            msg = _tick(ws, engine, ACT_LISTEN, SILENCE)
            assert msg["name"] == "ACT_LISTEN" and "guard" not in msg
        assert session.speech_seen_in_span is True
        assert client.get("/health").json()["guard_counts"].get("pre_speech_silence", 0) == 0
        levels = _frame_levels(engine)
        assert sum(level > -50.0 for level in levels) == 2 * FRAMES_PER_STEP, "the quiet speech left the KV"


def test_b2_quiet_speech_on_a_new_connection_is_never_muted() -> None:
    engine, app, client = _server()
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in range(8):
            msg = _tick(ws, engine, ACT_LISTEN, tone(-42.0, i))
            assert msg["name"] == "ACT_LISTEN" and "guard" not in msg, f"tick {i + 1}"
        assert app.state.runtime.session.speech_seen_in_span is True


def test_b2_a_noise_heard_long_ago_does_not_keep_a_later_listen_on_silence_alive() -> None:
    engine, _app, client = _server()
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in range(2):
            _tick(ws, engine, ACT_IDLE, tone(-30.0, i))  # a click: heard, but the probe says IDLE, nothing latches
        for _ in range(4):
            _tick(ws, engine, ACT_IDLE, SILENCE)
        msg = _tick(ws, engine, ACT_LISTEN, SILENCE)
        assert (msg["name"], msg["guard"]) == ("ACT_IDLE", "pre_speech_silence")


# ---------------------------------------------------------------------------
# B5. A probe SPEAK on a tick that holds sound waits one tick
# ---------------------------------------------------------------------------


def _session(**cfg: object) -> tuple[StrictKVEngine, DuplexSession]:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0, **cfg))
    session.start()
    return engine, session


def _step(engine: StrictKVEngine, session: DuplexSession, act: int, counter: int, **kw: object):
    engine.decisions.append(act)
    res = session.step_audio(pcm_tick(counter, FRAMES_PER_STEP), **kw)
    assert res is not None
    return res


def test_b5_a_voiced_speak_is_held_one_tick_and_never_starts_the_reply_mid_word() -> None:
    engine, session = _session()
    held = _step(engine, session, ACT_SPEAK, 1, veto_speak=True)
    assert (held.decision, held.raw_decision, held.speak_held) == (ACT_LISTEN, ACT_SPEAK, True)
    assert engine.in_audio_span and not session.playing and session.history == []
    assert session.speech_seen_in_span is True  # held as a LISTEN: the voiced tick counts as speech
    assert len(engine.audio_blocks()[-1]) == FRAMES_PER_STEP
    released = _step(engine, session, ACT_SPEAK, 2, veto_speak=False)  # the next tick is silent
    assert (released.decision, released.speak_held) == (ACT_SPEAK, False)
    assert not engine.in_audio_span


def test_b5_a_probe_that_keeps_saying_speak_over_sound_gets_its_reply_after_one_hold() -> None:
    engine, session = _session()
    results = [_step(engine, session, ACT_SPEAK, i, veto_speak=True) for i in (1, 2)]
    assert [(r.decision, r.speak_held) for r in results] == [(ACT_LISTEN, True), (ACT_SPEAK, False)]


def test_b5_the_hold_is_rearmed_by_any_other_answer() -> None:
    engine, session = _session()
    decisions = []
    for i, act in enumerate((ACT_SPEAK, ACT_LISTEN, ACT_SPEAK), start=1):
        res = _step(engine, session, act, i, veto_speak=True)
        decisions.append((res.decision, res.speak_held))
    assert decisions == [(ACT_LISTEN, True), (ACT_LISTEN, False), (ACT_LISTEN, True)]


def test_b5_a_forced_speak_is_a_safety_valve_and_is_never_held() -> None:
    engine, session = _session()
    res = _step(engine, session, ACT_LISTEN, 1, veto_speak=True, force_decision=ACT_SPEAK)
    assert (res.decision, res.speak_held) == (ACT_SPEAK, False)


def test_b5_without_the_veto_a_speak_goes_straight_through() -> None:
    engine, session = _session()
    res = _step(engine, session, ACT_SPEAK, 1)
    assert (res.decision, res.speak_held) == (ACT_SPEAK, False)


def test_b5_a_hold_does_not_count_towards_speak_confirmation() -> None:
    engine, session = _session(speak_confirm_ticks=2)
    seen = [_step(engine, session, ACT_SPEAK, i, veto_speak=True) for i in (1, 2, 3)]
    assert [(r.decision, r.speak_held) for r in seen] == [(ACT_LISTEN, True), (ACT_LISTEN, False), (ACT_SPEAK, False)]


def test_b5_over_the_wire_the_hold_is_visible_and_counted() -> None:
    engine, app, client = _server(hold_speak_on_voice=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        held = _tick(ws, engine, ACT_SPEAK, tone(-30.0, 1))
        assert (held["name"], held["raw_decision"], held["guard"]) == ("ACT_LISTEN", ACT_SPEAK, "speak_hold")
        assert app.state.runtime.session.playing is False and app.state.runtime.session.history == []
        engine.generation.extend([engine.tokenize(c)[0] for c in "はい。"] + [engine.tokenize("\n")[0]])
        engine.generation.clear()
        engine.say("はい。")
        released = _tick(ws, engine, ACT_SPEAK, SILENCE)
        assert released["name"] == "ACT_SPEAK" and "guard" not in released
        _until(ws, "reply.done")
        assert client.get("/health").json()["guard_counts"]["speak_hold"] == 1


def test_b5_the_guard_does_not_hold_unless_it_is_asked_to() -> None:
    assert GuardConfig().hold_speak_on_voice is False  # the library default keeps the old behaviour
    engine, _app, client = _server()
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        assert _tick(ws, engine, ACT_SPEAK, tone(-30.0, 1))["name"] == "ACT_SPEAK"
        _until(ws, "reply.done")
    assert parse_args(["--model", "m", "--mmproj", "p"]).hold_speak_on_voice is True
    assert parse_args(["--model", "m", "--mmproj", "p", "--no-hold-speak-on-voice"]).hold_speak_on_voice is False


def test_b5_the_span_cap_still_forces_a_reply_on_a_voiced_tick() -> None:
    """A guard-forced SPEAK on sound is the cap on an endless utterance: the hold must not delay it."""
    engine, _app, client = _server(hold_speak_on_voice=True, max_listen_seconds=0.9)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in range(1, 5):
            assert _tick(ws, engine, ACT_LISTEN, tone(-30.0, i))["name"] == "ACT_LISTEN"
        engine.say("はい。")
        forced = _tick(ws, engine, ACT_LISTEN, tone(-30.0, 5))
        assert (forced["name"], forced["guard"]) == ("ACT_SPEAK", "span_cap")
        _until(ws, "reply.done")


def test_b5_the_silence_guard_still_forces_a_reply_after_speech() -> None:
    engine, _app, client = _server(hold_speak_on_voice=True, silence_ticks=3)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in (1, 2):
            _tick(ws, engine, ACT_LISTEN, tone(-30.0, i))
        names = []
        for _ in range(3):
            engine.say("はい。")
            names.append(_tick(ws, engine, ACT_LISTEN, SILENCE).get("guard"))
        assert names == [None, None, "silence"]
        _until(ws, "reply.done")


# ---------------------------------------------------------------------------
# B7. A rollback drops the partial frame and the hidden states of the rewound audio
# ---------------------------------------------------------------------------


def test_b7_rollback_clears_the_partial_frame_and_the_frame_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, lib = _real_engine(monkeypatch)
    engine.open_audio_span([BOA_ID])
    mark = engine.checkpoint()
    pcm = pcm_tick(1, 4)[: 3 * AUDIO_FRAME_SAMPLES + 100]  # three whole frames and 100 loose samples
    assert engine.push_audio_pcm(pcm, compute_embeddings=True) == 3
    assert engine.get_last_n_embeddings(3).shape == (3, DIM)

    engine.rollback(mark)
    assert engine.cur_pos == mark == len(lib.kv)
    with pytest.raises(RuntimeError):  # the embeddings belonged to frames that are gone
        engine.get_last_n_embeddings(1)
    # The 100 samples belonged to the rewound audio: 540 new ones must not complete a frame with them.
    assert engine.push_audio_pcm(pcm_tick(2, 1)[:540]) == 0
    assert engine.push_audio_pcm(pcm_tick(3, 1)[:100]) == 1
    assert lib.errors == []


def test_b7_rolling_back_to_where_it_already_is_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _lib = _real_engine(monkeypatch)
    engine.open_audio_span([BOA_ID])
    engine.push_audio_pcm(pcm_tick(1, 3)[: 2 * AUDIO_FRAME_SAMPLES + 100], compute_embeddings=True)
    engine.rollback(engine.checkpoint())
    assert engine.get_last_n_embeddings(2).shape == (2, DIM)
    assert engine.push_audio_pcm(pcm_tick(2, 1)[:540]) == 1  # the loose 100 samples are still there
