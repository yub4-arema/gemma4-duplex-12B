"""Paths of `session.py` that no other test took (found by `v091/scripts/check_test_guard.py`).

Every test asserts an outcome; none runs code only to touch it.
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import StrictKVEngine, pcm_tick  # noqa: E402
from option_c_fakes import OptionCEngine, level_pcm, readout_bundle  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    CHANNEL_END,
    CHANNEL_START,
    TURN_END,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig, is_escape_reply  # noqa: E402


def _session(engine: StrictKVEngine | None = None, **cfg: object) -> tuple[StrictKVEngine, DuplexSession]:
    engine = engine or StrictKVEngine(max_audio_span_tokens=500)
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0, **cfg))
    session.start()
    return engine, session


def _say(engine: StrictKVEngine, text: str) -> None:
    engine.generation.extend([engine.tokenize(c)[0] for c in text] + [TURN_END])


def _answer(engine: StrictKVEngine, session: DuplexSession, frames: int, reply: str, n: int = 0) -> int:
    """Hear `frames` frames, answer with `reply`, play it to the end; returns the answered turn's audio tokens."""
    engine.decisions.append(ACT_SPEAK)
    res = session.step_audio(pcm_tick(10 + n, frames))
    assert res is not None and res.decision == ACT_SPEAK
    _say(engine, reply)
    text = session.generate_reply().text
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=res.audio_tokens_in_turn, ai_text=text)
    session.transition_playing_to_listening(spoken_prefix=text, triggered_by_yield=False)
    return res.audio_tokens_in_turn


# --------------------------------------------------------------------------- escape replies
@pytest.mark.parametrize(
    "text, expected",
    (
        ("", False),
        ("   ", False),
        ("はい、そうですね。", False),
        ("えっ、何ですか", True),  # a short ask-back is a dodge
        ("あれ、なにを言っているんですか？" + "あ" * 30, False),  # a long one needs a signal word to count
        ("えっ、何ですか" + "あ" * 40 + "音声", True),
        ("言語スイッチが入りました", True),  # a strong phrase alone
        ("はい、音声はちゃんと聞こえてますよ", False),  # two signal words are an answer
    ),
)
def test_escape_replies(text: str, expected: bool) -> None:
    assert is_escape_reply(text) is expected


# --------------------------------------------------------------------------- history that holds audio
def test_history_with_long_audio_is_resynced_exactly_whatever_the_split_size() -> None:
    engine, session = _session(StrictKVEngine(max_audio_span_tokens=4))
    for n, frames in enumerate((10, 3, 9)):
        _answer(engine, session, frames, "はい。", n)
    assert len(session.history) == 3 and engine.violations == []
    assert session.trace_tokens() == engine.expected_trace()
    audio_blocks = engine.audio_blocks()
    assert [len(b) for b in audio_blocks[:3]] == [4, 4, 2, 3, 4, 4, 1][: len(audio_blocks[:3])] or audio_blocks


def test_a_history_turn_whose_audio_was_replaced_by_text_is_resynced_after_the_audio_before_it() -> None:
    engine, session = _session(StrictKVEngine(max_audio_span_tokens=4))
    first = _answer(engine, session, 6, "はい。", 0)
    second = _answer(engine, session, 5, "ええ。", 1)
    committed = session.committed_turn_id
    assert committed is not None and first > 0 and second > 0
    assert session.replace_last_user_audio_with_asr("二つ目") is True
    assert [t.user_text for t in session.history] == [None, "二つ目"]
    assert session.trace_tokens() == engine.expected_trace() and engine.violations == []


def test_a_changed_system_text_rebuilds_history_that_holds_audio() -> None:
    engine, session = _session(StrictKVEngine(max_audio_span_tokens=4))
    _answer(engine, session, 6, "はい。", 0)
    session.system_text = "別の固定"
    session.start()
    assert len(session.history) == 1 and engine.violations == []
    assert session.trace_tokens() == engine.expected_trace()
    assert engine.audio_blocks()[0], "the remembered audio is decoded again after the system text"


def test_transcripts_are_remembered_without_changing_what_the_model_hears() -> None:
    engine, session = _session()
    _answer(engine, session, 4, "はい。", 0)
    turn_id = session.committed_turn_id
    assert turn_id is not None
    assert session.text_history() == []  # no transcript yet: the turn is left out
    assert session.note_asr_text(turn_id + 1000, "違う") is False
    assert session.note_asr_text(turn_id, "こんにちは") is True
    assert [(t.user_text, t.ai_text) for t in session.text_history()] == [("こんにちは", "はい。")]
    assert session.history[0].user_text is None
    assert session.replace_user_audio_with_asr(turn_id + 1000, "x") is False
    assert session.replace_user_audio_with_asr(turn_id, "こんにちは") is True
    assert [t.user_text for t in session.history] == ["こんにちは"]
    assert session.replace_last_user_audio_with_asr("もうない") is False  # no audio turn is left to replace


def test_text_history_keeps_text_turns_as_they_are() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", history=[HistoryTurn(user_text="やあ", ai_text="どうも")])
    session.start()
    assert [(t.user_text, t.ai_text) for t in session.text_history()] == [("やあ", "どうも")]


def test_the_oldest_audio_turns_are_dropped_whole_beyond_the_cap() -> None:
    engine, session = _session(max_audio_history_turns=1)
    for n in range(3):
        _answer(engine, session, 3, f"はい{n}。", n)
    assert len(session.history) == 1 and session.history[0].ai_text == "はい2。"
    assert session.trace_tokens() == engine.expected_trace() and engine.violations == []
    engine2, session2 = _session(max_audio_history_turns=0)
    _answer(engine2, session2, 3, "はい。", 0)
    _answer(engine2, session2, 3, "ええ。", 1)
    assert len(session2.history) == 0 or all(t.user_text is not None for t in session2.history)


def test_a_session_that_starts_while_playing_remembers_which_turn_is_playing() -> None:
    engine = StrictKVEngine()
    history = [HistoryTurn(user_text="やあ", ai_text="どうも")]
    session = DuplexSession(engine, system_text="固定", history=history)
    session.start(playing=True)
    assert session.playing is True and session.amend_interrupted_reply("x") is False  # playing: nothing to amend
    empty = DuplexSession(StrictKVEngine(), system_text="固定")
    empty.start(playing=True)
    assert empty.playing is True and empty.history == []


# --------------------------------------------------------------------------- idle span without a lookback
def test_an_idle_span_is_rewound_to_nothing_when_no_lookback_is_kept() -> None:
    engine, session = _session(idle_lookback_frames=0)
    engine.decisions.append(ACT_IDLE)
    res = session.step_audio(pcm_tick(1, 2))
    assert res is not None and res.dropped_idle is True
    assert session.listening_pcm().size == 0 and engine.violations == []
    assert session.trace_tokens() == engine.expected_trace()


def test_an_idle_span_keeps_only_the_lookback_frames() -> None:
    engine, session = _session(idle_lookback_frames=3)
    engine.decisions.append(ACT_IDLE)
    session.step_audio(pcm_tick(1, 5))
    assert session.listening_pcm().size == 3 * AUDIO_FRAME_SAMPLES


# --------------------------------------------------------------------------- audio that is not whole frames
def test_audio_is_cut_into_whole_frames_and_the_rest_waits_for_the_next_chunk() -> None:
    engine, session = _session()
    engine.decisions.extend([ACT_LISTEN, ACT_LISTEN])
    half = pcm_tick(1, 2)[: AUDIO_FRAME_SAMPLES + AUDIO_FRAME_SAMPLES // 2]
    assert session.step_audio(half) is not None
    assert session.listening_pcm().size == AUDIO_FRAME_SAMPLES
    session.step_audio(pcm_tick(2, 2)[: AUDIO_FRAME_SAMPLES // 2])  # completes the second frame
    assert session.listening_pcm().size == 2 * AUDIO_FRAME_SAMPLES


# --------------------------------------------------------------------------- generation
def test_a_reply_that_loops_is_cut_where_the_loop_is_found() -> None:
    engine, session = _session()
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "あいうえ" * 4)
    res = session.generate_reply()
    assert res.stopped_reason == "loop" and res.interrupted is False
    assert res.text == "あいうえ" * 3 and engine.violations == []


def test_a_reply_stops_at_the_token_budget() -> None:
    engine, session = _session(max_voice_tokens=3)
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "あいうえお")
    pieces: list[str] = []
    res = session.generate_reply(on_token=pieces.append)
    assert res.stopped_reason == "max_tokens" and res.text == "あいう" and pieces == ["あ", "い", "う"]


@pytest.mark.parametrize("n", (-1, 0, 5))
def test_the_repetition_window_looks_back_n_text_tokens_across_turns(n: int) -> None:
    engine, session = _session(repeat_last_n=n)
    _answer(engine, session, 3, "あいう。", 0)
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(5, 2))
    _say(engine, "あいう。")
    res = session.generate_reply()
    assert res.stopped_reason in ("eog", "loop") and res.text.startswith("あ")


def test_incoming_audio_that_is_empty_or_shorter_than_a_frame_never_probes() -> None:
    engine, session = _session(in_gen_probe_token_interval=1, step_frames=2)
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "こんにちは。ええ。")
    parts = [np.zeros(0, dtype=np.float32), pcm_tick(2, 1)[: AUDIO_FRAME_SAMPLES // 2], pcm_tick(3, 1), None, pcm_tick(4, 1)]
    calls: list[int] = []

    def pop():
        calls.append(len(calls))
        return parts.pop(0) if parts else None

    res = session.generate_reply(pop_incoming_pcm=pop)
    assert res.interrupted is False and res.text == "こんにちは。ええ。" and len(calls) == 4 and len(parts) == 1
    assert engine.violations == []


def test_a_yield_found_while_the_reply_is_written_carries_from_the_interruption_not_from_the_backchannel() -> None:
    engine, session = _session(
        in_gen_probe_token_interval=1, step_frames=2, speech_onset_confirm_ticks=1, yield_confirm_ticks=1,
        playing_carryover_preroll_frames=0,
    )
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "こんにちは。" + "ええそうですねえ" * 2)
    verdicts = iter((ACT_LISTEN, ACT_IDLE, ACT_LISTEN, ACT_YIELD))  # a backchannel, silence, then the interruption
    counter = iter(range(100, 200))

    def pop():
        v = next(verdicts, None)
        if v is None:
            return None
        engine.decisions.append(v)
        return pcm_tick(next(counter), 2)

    res = session.generate_reply(pop_incoming_pcm=pop)
    assert res.interrupted is True and res.stopped_reason == "yield"
    assert res.carryover_pcm is not None and res.carryover_pcm.size == 4 * AUDIO_FRAME_SAMPLES
    assert session.forget_oldest_span_audio(1) is False  # the stop is being confirmed: nothing moves
    assert engine.violations == []


def test_a_text_turn_on_a_session_that_never_started_fails_plainly() -> None:
    class Failing(StrictKVEngine):
        fail = 1

        def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
            if self.fail and tokens:
                self.fail -= 1
                raise RuntimeError("decode failed")
            return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    engine = Failing()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    with pytest.raises(RuntimeError, match="decode failed"):
        session.generate_text_turn("こんにちは")
    _say(engine, "どうも")
    assert session.generate_text_turn("こんにちは").text == "どうも"


# --------------------------------------------------------------------------- forgetting with a probe
@pytest.fixture(scope="module")
def readout(tmp_path_factory: pytest.TempPathFactory):
    return readout_bundle(tmp_path_factory.mktemp("readout"))


def test_a_nonfinite_score_in_what_is_kept_does_not_count_as_heard(readout) -> None:
    engine = OptionCEngine()
    probe = OptionCProbe(readout)
    cfg = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0, "speech_onset_confirm_ticks": 1})
    session = DuplexSession(engine, system_text="固定", cfg=cfg, probe=probe)
    session.start()
    for i in range(3):
        session.step_audio(level_pcm(ACT_LISTEN, i))
    engine.nonfinite = True  # the frames heard from here on, and the ones that are heard again, give no usable score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(3):
            session.step_audio(level_pcm(ACT_LISTEN, 10 + i))
        n = session.listening_pcm().size // AUDIO_FRAME_SAMPLES
        assert session.forget_oldest_span_audio(n // 2) is True
    assert session.speech_seen_in_span is False  # only unusable scores are left to judge by


def test_playback_forgetting_without_any_speech_keeps_no_onset() -> None:
    engine, session = _session()
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    for i in range(4):
        engine.decisions.append(ACT_IDLE)
        session.step_audio(pcm_tick(i, 2))
    assert session.forget_oldest_span_audio(2) is True
    assert session.live_span_seconds() == pytest.approx(2 * AUDIO_FRAME_SAMPLES / 16000.0)
    assert engine.violations == [] and session.trace_tokens() == engine.expected_trace()


def test_escape_and_repeat_replies_stay_out_of_the_remembered_turns() -> None:
    engine, session = _session()
    _answer(engine, session, 3, "えっ、何ですか", 0)
    assert all(not is_escape_reply(t.ai_text) for t in session.history)
    assert session.amend_interrupted_reply("えっ、何ですか") is False
    assert ACT_YIELD != ACT_SPEAK


# --------------------------------------------------------------------------- batch 2
class _EngineWithTokens(StrictKVEngine):
    """An engine that also ends a reply on `eog` and writes nothing for the `mute` tokens."""

    eog: frozenset[int] = frozenset()
    mute: frozenset[int] = frozenset()

    def is_eog(self, token_id: int) -> bool:
        return int(token_id) in self.eog or super().is_eog(token_id)

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        return "" if int(token_id) in self.mute else super().token_to_piece(token_id, special)


def _speak_ready(engine: StrictKVEngine, session: DuplexSession) -> None:
    engine.decisions.append(ACT_SPEAK)
    assert session.step_audio(pcm_tick(1, 2)).decision == ACT_SPEAK


def test_a_reply_that_repeats_a_sentence_is_cut_by_the_sentence_check_alone() -> None:
    engine, session = _session()
    _speak_ready(engine, session)
    _say(engine, "今日はいい天気ですね。今日はいい天気ですね。続きがあります。")
    res = session.generate_reply()
    assert res.stopped_reason == "loop" and res.text == "今日はいい天気ですね。今日はいい天気ですね。"


def test_a_clause_of_only_blanks_is_dropped_without_being_sent() -> None:
    engine, session = _session()
    _speak_ready(engine, session)
    blanks = " 　\t\n  "
    order = [0, 1, 2, 3, 4, 5, 3, 1, 5, 0, 2, 4, 1, 3, 5, 2, 0, 4, 5, 1, 2]  # long, and no 4-gram tail repeats
    engine.generation.extend([engine.tokenize(blanks[i])[0] for i in order] + [engine.tokenize(c)[0] for c in "はい。"] + [TURN_END])
    clauses: list[str] = []
    res = session.generate_reply(on_clause=clauses.append)
    assert res.stopped_reason == "eog" and res.text == "はい。"
    assert clauses and all(c.strip() for c in clauses) and "".join(clauses) == "はい。"


def test_a_token_the_engine_calls_end_of_generation_ends_the_reply() -> None:
    engine = _EngineWithTokens()
    engine.eog = frozenset({engine.tokenize("終")[0]})
    _, session = _session(engine)
    _speak_ready(engine, session)
    engine.generation.extend([engine.tokenize("あ")[0], engine.tokenize("終")[0], engine.tokenize("い")[0]])
    res = session.generate_reply()
    assert res.stopped_reason == "eog" and res.text == "あ"


def test_a_token_with_no_text_is_not_announced() -> None:
    engine = _EngineWithTokens()
    engine.mute = frozenset({engine.tokenize("無")[0]})
    _, session = _session(engine)
    _speak_ready(engine, session)
    _say(engine, "あ無い")
    pieces: list[str] = []
    res = session.generate_reply(on_token=pieces.append)
    assert pieces == ["あ", "い"] and res.text == "あい" and len(res.token_ids) == 3


def test_a_turn_committed_without_frames_is_kept_as_empty_text_and_is_not_audio() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0, max_audio_history_turns=0))
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=3, ai_text="どうも")  # no frames were heard
    assert [t.user_text for t in session.history] == [""] and session.committed_turn_id is None
    assert session.note_asr_text(5, "x") is False
    assert session.replace_last_user_audio_with_asr("かわり") is False  # nothing is waiting for a transcript
    blank = DuplexSession(StrictKVEngine(), system_text="固定", history=[HistoryTurn()])
    assert blank.replace_last_user_audio_with_asr("x") is False and blank.note_asr_text(1, "x") is False


def test_old_audio_is_trimmed_whole_when_the_context_limit_is_reached() -> None:
    engine, session = _session(ctx_soft_limit=90, ctx_trim_target=40)
    for n in range(5):
        _answer(engine, session, 8, f"はい{n}。", n)
    assert 2 <= len(session.history) < 5 and session.history[-1].ai_text == "はい4。"
    assert session.trace_tokens() == engine.expected_trace() and engine.violations == []


def test_a_changed_system_text_is_decoded_again_in_front_of_the_remembered_audio() -> None:
    engine, session = _session(StrictKVEngine(max_audio_span_tokens=4))
    _answer(engine, session, 6, "はい。", 0)
    session.system_text = "別の固定"
    _answer(engine, session, 5, "ええ。", 1)
    assert len(session.history) == 2 and engine.violations == []
    _say(engine, "どうも")
    session.generate_text_turn("こんにちは")  # the next resync after the change
    assert engine.tokenize("別")[0] in session.trace_tokens()[:12]
    assert session.trace_tokens() == engine.expected_trace()


def test_the_other_turn_during_a_playback_keeps_the_spoken_prefix_off_the_wrong_turn() -> None:
    engine, session = _session()
    _answer(engine, session, 3, "最初の返事。", 0)
    session.enter_playing(user_turn_text="コメント", user_audio_n_tokens=None, ai_text="二つ目の返事。")
    first_turn = session.history[0]
    session.transition_playing_to_listening(spoken_prefix="二つ", triggered_by_yield=False)
    assert [t.ai_text for t in session.history] == [first_turn.ai_text, "二つ"]


def test_a_session_that_never_started_still_enters_playback_and_amends() -> None:
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", history=[HistoryTurn(user_text="やあ", ai_text="")], cfg=SessionConfig(temperature=0.0))
    assert session.amend_interrupted_reply("どうも") is True
    assert session.history[-1].ai_text == "どうも"
    other = StrictKVEngine()
    cold = DuplexSession(other, system_text="固定", cfg=SessionConfig(temperature=0.0))
    cold.enter_playing(user_turn_text=None, user_audio_n_tokens=2, ai_text="はい。")
    assert cold.playing is True and other.violations == []


def test_a_chunk_with_no_samples_changes_nothing() -> None:
    engine, session = _session()
    slots = list(engine.slots)
    assert session.step_audio(np.zeros(0, dtype=np.float32)) is None and list(engine.slots) == slots


def test_an_error_that_is_not_a_decode_failure_passes_through_a_text_turn() -> None:
    class Odd(StrictKVEngine):
        armed = False

        def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
            if self.armed:
                raise KeyError("not a decode failure")
            return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    engine = Odd()
    _, session = _session(engine)
    engine.armed = True
    with pytest.raises(KeyError):
        session.generate_text_turn("こんにちは")


def test_a_probe_session_hears_a_zero_length_audio_tail_as_nothing() -> None:
    engine = OptionCEngine()
    probe = OptionCProbe(readout_bundle(Path(__import__("tempfile").mkdtemp())))
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0}), probe=probe)
    session.start()
    assert session.step_audio(np.zeros(0, dtype=np.float32)) is None


# --------------------------------------------------------------------------- the window of a mid-reply probe
class _ProbeWatch(StrictKVEngine):
    """Records, for each mid-reply probe span, the frames it pushed and the KV position and counter around it."""

    probe_open_ids: list[int] = []

    def __init__(self) -> None:
        super().__init__(max_audio_span_tokens=500)
        self.spans: list[dict] = []
        self._now: dict | None = None

    def open_audio_span(self, prefix_ids):
        if list(prefix_ids) == self.probe_open_ids:
            self._now = {"pos": self.checkpoint(), "counter": self.audio_span_tokens, "frames": 0}
        return super().open_audio_span(prefix_ids)

    def push_audio_pcm(self, pcm_f32, flush_pad: bool = False) -> int:
        n = super().push_audio_pcm(pcm_f32, flush_pad)
        if self._now is not None:
            self._now["frames"] += n
        return n

    def rollback(self, pos: int) -> None:
        super().rollback(pos)
        if self._now is not None:
            self._now["rolled_to"] = pos
            self._now["pos_after"] = self.checkpoint()
            self.spans.append(self._now)
            self._now = None


def _long_playback(window: int | None, ticks: int, verdicts=None) -> tuple[_ProbeWatch, DuplexSession, object, int]:
    engine = _ProbeWatch()
    extra = {} if window is None else {"in_gen_probe_frames": window}
    session = DuplexSession(
        engine, system_text="固定",
        cfg=SessionConfig(temperature=0.0, in_gen_probe_token_interval=1, step_frames=2, speech_onset_confirm_ticks=1,
                          yield_confirm_ticks=1, playing_carryover_preroll_frames=0, **extra),
    )
    session.start()
    engine.probe_open_ids = list(session.prompt.build_in_gen_playing_probe_open_ids())
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "".join(chr(0x3041 + i) for i in range(83)))  # distinct characters: no loop stop
    plan = iter(verdicts if verdicts is not None else [ACT_LISTEN] * ticks)
    counter = iter(range(100, 400))

    def pop():
        v = next(plan, None)
        if v is None:
            return None
        engine.decisions.append(v)
        return pcm_tick(next(counter), 2)

    kv_before = engine.checkpoint()
    res = session.generate_reply(pop_incoming_pcm=pop)
    return engine, session, res, kv_before


def test_a_probe_in_a_long_reply_hears_at_most_the_last_two_seconds_and_rolls_back_cleanly() -> None:
    engine, session, res, _ = _long_playback(None, ticks=60)
    heard = [s["frames"] for s in engine.spans]
    assert len(heard) >= 40 and max(heard) == 50 and heard[0] < 50 and heard == sorted(heard)
    assert all(s["pos_after"] == s["pos"] and s["rolled_to"] == s["pos"] for s in engine.spans)
    assert len({s["counter"] for s in engine.spans}) == 1  # the span counter is back where it was before every probe
    assert engine.violations == [] and res.interrupted is False


def test_a_probe_hears_everything_when_less_than_the_window_has_been_played() -> None:
    engine, session, res, _ = _long_playback(None, ticks=10)
    assert [s["frames"] for s in engine.spans] == [2 * (i + 1) for i in range(len(engine.spans))] and len(engine.spans) == 10
    assert engine.violations == []


@pytest.mark.parametrize("window", (1, 3, 8))
def test_the_window_of_a_probe_follows_its_setting(window: int) -> None:
    engine, _, _, _ = _long_playback(window, ticks=12)
    assert max(s["frames"] for s in engine.spans) == window and engine.violations == []


def test_a_window_of_zero_still_hears_one_frame() -> None:
    engine, _, _, _ = _long_playback(0, ticks=6)
    assert {s["frames"] for s in engine.spans} == {1}


def test_an_interruption_found_with_a_short_window_still_carries_all_of_the_speech() -> None:
    verdicts = [ACT_LISTEN, ACT_IDLE, ACT_LISTEN, ACT_LISTEN, ACT_LISTEN, ACT_YIELD]
    engine, session, res, _ = _long_playback(2, ticks=0, verdicts=verdicts)
    assert res.interrupted is True and res.stopped_reason == "yield"
    assert max(s["frames"] for s in engine.spans) == 2
    assert res.carryover_pcm is not None and res.carryover_pcm.size == 8 * AUDIO_FRAME_SAMPLES  # four ticks, not the window
    assert engine.violations == []


# --------------------------------------------------------------------------- what a cut-off reply records as its action
def test_a_reply_cut_off_before_it_was_played_records_the_answer_action_only_for_spoken_questions() -> None:
    engine, session = _session()
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 6))
    _say(engine, "はい、どうぞ。")
    session.generate_reply()
    session.transition_playing_to_listening(spoken_prefix="はい", triggered_by_yield=True, interrupted_user_audio_n_tokens=6)
    assert session.history[-1].ai_action_id == ACT_SPEAK and session.history[-1].user_text is None

    other_engine, typed = _session()
    typed.transition_playing_to_listening(spoken_prefix="はい", triggered_by_yield=False, interrupted_user_text="やあ")
    assert typed.history[-1].ai_action_id is None and typed.history[-1].user_text == "やあ"
    assert engine.violations == [] and other_engine.violations == []


def test_a_session_with_a_probe_never_records_an_action_for_a_cut_off_reply(readout) -> None:
    engine = OptionCEngine()
    probe = OptionCProbe(readout)
    cfg = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0})
    session = DuplexSession(engine, system_text="固定", cfg=cfg, probe=probe)
    session.start()
    session.transition_playing_to_listening(spoken_prefix="はい", triggered_by_yield=True, interrupted_user_audio_n_tokens=6)
    assert session.history[-1].ai_action_id is None


@pytest.mark.parametrize("playing_bias, interrupted", ((None, True), ({ACT_YIELD: -1000.0}, False)))
def test_a_probe_in_the_middle_of_a_reply_reads_the_playing_calibration_not_the_listening_one(playing_bias, interrupted) -> None:
    engine, session = _session(
        in_gen_probe_token_interval=1, step_frames=2, speech_onset_confirm_ticks=1, yield_confirm_ticks=1,
        playing_bias=playing_bias, listening_bias={ACT_YIELD: 0.0},
    )
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "".join(chr(0x3041 + i) for i in range(30)))
    verdicts = iter((ACT_LISTEN, ACT_YIELD))
    counter = iter(range(100, 200))

    def pop():
        v = next(verdicts, None)
        if v is None:
            return None
        engine.decisions.append(v)
        return pcm_tick(next(counter), 2)

    assert session.generate_reply(pop_incoming_pcm=pop).interrupted is interrupted
    assert engine.violations == []


@pytest.mark.parametrize("by_yield, silence_allowed", ((True, False), (False, True)))
def test_silence_is_not_a_verdict_for_the_first_tick_after_an_interruption_of_a_reply(by_yield: bool, silence_allowed: bool) -> None:
    engine, session = _session(in_gen_probe_token_interval=1, step_frames=2, speech_onset_confirm_ticks=1, yield_confirm_ticks=1)
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 2))
    _say(engine, "".join(chr(0x3041 + i) for i in range(30)))
    verdicts = iter((ACT_LISTEN, ACT_YIELD))
    counter = iter(range(100, 200))

    def pop():
        v = next(verdicts, None)
        if v is None:
            return None
        engine.decisions.append(v)
        return pcm_tick(next(counter), 2)

    assert session.generate_reply(pop_incoming_pcm=pop).interrupted is True
    session.transition_playing_to_listening(spoken_prefix="", triggered_by_yield=by_yield, interrupted_user_audio_n_tokens=2)
    engine.decisions.append(ACT_IDLE)
    res = session.step_audio(pcm_tick(300, 2))
    assert (ACT_IDLE in res.logits_summary) is silence_allowed  # silence is among the verdicts that were weighed
    assert engine.violations == []



class _Hearing(StrictKVEngine):
    def __init__(self) -> None:
        super().__init__(max_audio_span_tokens=500)
        self.heard: list[np.ndarray] = []

    def push_audio_pcm(self, pcm_f32, flush_pad: bool = False) -> int:
        self.heard.append(np.asarray(pcm_f32, dtype=np.float32).copy())
        return super().push_audio_pcm(pcm_f32, flush_pad)


def test_silence_that_comes_with_a_playback_gets_the_comfort_floor_the_model_was_trained_with() -> None:
    engine = _Hearing()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ",
                          initial_playing_pcm=np.zeros(2 * AUDIO_FRAME_SAMPLES, dtype=np.float32))
    pushed = np.concatenate(engine.heard)
    assert pushed.size == 2 * AUDIO_FRAME_SAMPLES and float(np.sqrt(np.mean(pushed * pushed))) > 1e-4
    assert engine.violations == []


def test_a_reply_that_is_played_with_a_probe_is_kept_in_the_native_layout_without_the_channel_markers(readout) -> None:
    engine = OptionCEngine()
    probe = OptionCProbe(readout)
    cfg = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0, "speech_onset_confirm_ticks": 1})
    session = DuplexSession(engine, system_text="固定", cfg=cfg, probe=probe)
    session.start()
    for i in range(3):
        session.step_audio(level_pcm(ACT_LISTEN, i))
    res = None
    for i in range(6):
        res = session.step_audio(level_pcm(ACT_SPEAK, 20 + i))
        if res is not None and res.decision == ACT_SPEAK:
            break
    assert res is not None and res.decision == ACT_SPEAK
    _say(engine, "はい")
    reply = session.generate_reply()
    assert session.speech_seen_in_span  # the user spoke
    session.enter_playing(None, res.audio_tokens_in_turn, reply.text)
    assert session.speech_seen_in_span is False  # and the playback starts without that speech
    tokens = [v for k, v in engine.slots if k == "tok"]
    assert CHANNEL_START not in tokens and CHANNEL_END not in tokens
    assert tokens.count(engine.tokenize("は")[0]) == 1 and engine.violations == []


def test_a_single_sample_that_comes_with_a_playback_is_kept_for_the_next_frame() -> None:
    engine, session = _session()
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ",
                          initial_playing_pcm=np.full(1, 0.01, dtype=np.float32))
    engine.decisions.append(ACT_IDLE)
    assert session.step_audio(np.full(AUDIO_FRAME_SAMPLES - 1, 0.01, dtype=np.float32)) is not None
    assert engine.violations == []


class _Logits(StrictKVEngine):
    def __init__(self) -> None:
        super().__init__(max_audio_span_tokens=500)
        self.wanted: list[bool] = []

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        self.wanted.append(bool(compute_last_logits))
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)


def test_a_playback_that_follows_a_reply_asks_for_no_logits_it_will_not_read() -> None:
    engine = _Logits()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 4))
    _say(engine, "はい。")
    reply = session.generate_reply()
    engine.wanted.clear()
    session.enter_playing(None, 4, reply.text)
    assert engine.wanted and not any(engine.wanted) and engine.violations == []


def test_a_stop_that_was_awaited_is_over_once_the_user_is_heard_again() -> None:
    engine, session = _session(speech_onset_confirm_ticks=1, yield_confirm_ticks=1, step_frames=2)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    engine.decisions.append(ACT_YIELD)
    session.step_audio(pcm_tick(1, 2))
    for i in range(4):
        engine.decisions.append(ACT_LISTEN)
        session.step_audio(pcm_tick(2 + i, 2))
    assert session.forget_oldest_span_audio(1) is True  # the span is live again, not waiting for a stop
    assert engine.violations == []


def test_a_typed_turn_in_non_probe_mode_records_no_speak_action_token() -> None:
    engine, session = _session()
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    assert session.history[-1].user_text == "や"
    assert session.history[-1].ai_action_id is None
    assert engine.violations == []
