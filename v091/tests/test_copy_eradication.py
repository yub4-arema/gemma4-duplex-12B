"""Regressions for the copy fixes: cross-turn repeat penalty, raw-audio history window, copy quarantine (B4).

Why: on the real log 20261215_212302 the same reply came back 12 turns in a row. The penalty window held only the
reply being written, every past turn stayed as raw audio, and a copy of a reply entered history and seeded the next
one. `work/diag_loop_212302/report.md` has the measurements. The strict KV fake is the oracle: what the window or
the history is claimed to hold is compared with what the engine's KV really holds.
"""

from __future__ import annotations

import ast
from collections import deque
import difflib
from pathlib import Path
import sys

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import TOKEN, Harness, Params, StrictKVEngine, pcm_tick  # noqa: E402
from test_fsm_invariants import _turn  # noqa: E402
from tofu_duplex import session as session_module  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_SPEAK,
    AUDIO_PAD_ID,
    PROTECTED_REPEAT_IDS,
    TURN_END,
    apply_repetition_penalty,
)
from tofu_duplex.server import SERVING_SESSION_DEFAULTS, build_session_config, parse_args  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig, is_repeat_reply  # noqa: E402

ARGV = ["--model", "m", "--mmproj", "p"]


class ScriptEngine(StrictKVEngine):
    """Strict KV fake whose next sampled logits can be scripted, to make a close call between two tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.script: deque[np.ndarray] = deque()

    def get_last_logits(self) -> np.ndarray:
        if self.script:
            return self.script.popleft()
        return super().get_last_logits()

    def logits(self, scores: dict[int, float], floor: float = -50.0) -> np.ndarray:
        out = np.full(self.vocab_size, floor, dtype=np.float32)
        for token, value in scores.items():
            out[token] = value
        return out

    def ids(self, text: str) -> list[int]:
        return [self.tokenize(c)[0] for c in text]

    def kv_text(self) -> str:
        return "".join(self.token_to_piece(int(v)) for kind, v in self.slots if kind == TOKEN)

    def kv_text_ids(self) -> list[int]:
        return [int(v) for kind, v in self.slots if kind == TOKEN]


def _talk(engine: ScriptEngine, session: DuplexSession, reply: str, counter: int, stop: bool = True) -> str:
    """One user utterance answered with `reply`, heard to the end. Returns what the model wrote."""
    engine.decisions.append(ACT_SPEAK)
    engine.generation.extend(engine.ids(reply) + [TURN_END])
    res = session.step_audio(pcm_tick(counter, 2))
    assert res is not None and res.decision == ACT_SPEAK
    written = session.generate_reply().text
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=2, ai_text=written)
    if stop:
        session.transition_playing_to_listening(spoken_prefix=written, triggered_by_yield=False)
    return written


def _session(**cfg: object) -> tuple[ScriptEngine, DuplexSession]:
    engine = ScriptEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0, **cfg))
    session.start()
    return engine, session


def _consistent(engine: ScriptEngine, session: DuplexSession) -> None:
    assert engine.violations == [] and engine.literal_pad_decodes == 0
    assert session.trace_tokens() == engine.expected_trace()


# ---------------------------------------------------------------------------
# Cross-turn repeat penalty
# ---------------------------------------------------------------------------


class SamplerSpy:
    """Records every call of the reply sampler: the repetition window it got and the text the KV really holds."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.kv_of: ScriptEngine | None = None

    def __call__(self, original, logits, **kw):
        assert self.kv_of is not None, "arm the spy with the engine first"
        self.calls.append({**kw, "recent": [int(t) for t in kw["recent_token_ids"]], "kv_text": self.kv_of.kv_text_ids()})
        return original(logits, **kw)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> SamplerSpy:
    sampler = SamplerSpy()
    original = session_module._sample_reply_token
    monkeypatch.setattr(session_module, "_sample_reply_token", lambda logits, **kw: sampler(original, logits, **kw))
    return sampler


def test_the_penalty_window_holds_the_previous_reply_but_no_audio(spy: SamplerSpy) -> None:
    engine, session = _session(repeat_last_n=64)
    spy.kv_of = engine
    first = _talk(engine, session, "こんにちは、元気です", 1)
    before = len(spy.calls)
    _talk(engine, session, "今日はいい天気", 2)
    second_turn = spy.calls[before:]
    window = second_turn[0]["recent"]
    reply_ids = engine.ids(first)
    assert any(window[i : i + len(reply_ids)] == reply_ids for i in range(len(window))), "previous reply missing"
    assert AUDIO_PAD_ID not in window
    assert len(window) <= 64
    # Oracle: the window is the tail of the text in the real KV, nothing else and nothing more.
    assert window == second_turn[0]["kv_text"][-len(window) :]
    # The window then grows by what is being written.
    assert second_turn[1]["recent"] == window + [engine.ids("今")[0]][: len(second_turn[1]["recent"]) - len(window)]


def test_the_window_is_cut_to_repeat_last_n_text_tokens(spy: SamplerSpy) -> None:
    engine, session = _session(repeat_last_n=8)
    spy.kv_of = engine
    _talk(engine, session, "こんにちは、元気です", 1)
    before = len(spy.calls)
    _talk(engine, session, "今日はいい天気", 2)
    first_call = spy.calls[before]
    assert first_call["recent"] == first_call["kv_text"][-8:]


@pytest.mark.parametrize("cfg", ({"cross_turn_repeat_penalty": False}, {"repeat_last_n": 0}))
def test_without_the_option_only_the_reply_being_written_is_in_the_window(spy: SamplerSpy, cfg: dict) -> None:
    engine, session = _session(**cfg)
    spy.kv_of = engine
    _talk(engine, session, "こんにちは、元気です", 1)
    before = len(spy.calls)
    _talk(engine, session, "今日", 2)
    mine = spy.calls[before:]
    assert mine[0]["recent"] == []
    assert mine[1]["recent"] == [engine.ids("今")[0]]


def test_control_tokens_in_the_window_take_no_penalty_but_the_previous_reply_does(spy: SamplerSpy) -> None:
    engine, session = _session()
    spy.kv_of = engine
    first = _talk(engine, session, "こんにちは、元気です", 1)
    before = len(spy.calls)
    _talk(engine, session, "今日", 2)
    window = spy.calls[before]["recent"]
    flat = np.full(engine.vocab_size, 4.0, dtype=np.float32)
    out = apply_repetition_penalty(flat, window, repeat_penalty=1.5, repeat_last_n=64)
    for token in engine.ids(first):
        assert out[token] < 4.0, "a token of the previous reply escaped the penalty"
    penalised = set(np.flatnonzero(out != 4.0).tolist())
    assert not penalised & PROTECTED_REPEAT_IDS and TURN_END in PROTECTED_REPEAT_IDS | {TURN_END}
    assert out[TURN_END] == 4.0 and penalised <= set(window)


@pytest.mark.parametrize("cross_turn,expected_first", ((True, "う"), (False, "あ")))
def test_a_close_call_between_the_previous_replys_token_and_a_new_one_flips_with_the_window(
    cross_turn: bool, expected_first: str
) -> None:
    engine, session = _session(cross_turn_repeat_penalty=cross_turn, repeat_penalty=1.15)
    _talk(engine, session, "あい", 1)
    engine.decisions.append(ACT_SPEAK)
    assert session.step_audio(pcm_tick(2, 2)).decision == ACT_SPEAK
    # `あ` is what the last reply began with; 5.0 / 1.15 = 4.35 falls below 4.8 only when it is penalised.
    engine.script.extend(
        [engine.logits({engine.ids("あ")[0]: 5.0, engine.ids("う")[0]: 4.8}), engine.logits({TURN_END: 5.0})]
    )
    assert session.generate_reply().text == expected_first


@pytest.mark.parametrize("presence,expected_first", ((0.5, "う"), (0.0, "あ")))
def test_presence_penalty_lowers_a_token_the_window_already_holds(presence: float, expected_first: str) -> None:
    engine, session = _session(repeat_penalty=1.0, presence_penalty=presence)
    _talk(engine, session, "あい", 1)
    engine.decisions.append(ACT_SPEAK)
    assert session.step_audio(pcm_tick(2, 2)).decision == ACT_SPEAK
    engine.script.extend(
        [engine.logits({engine.ids("あ")[0]: 5.0, engine.ids("う")[0]: 4.8}), engine.logits({TURN_END: 5.0})]
    )
    assert session.generate_reply().text == expected_first


# ---------------------------------------------------------------------------
# Raw-audio history window
# ---------------------------------------------------------------------------


def _audio_turn(h: Harness, cap: int | None) -> list[bytes]:
    """One user turn heard as raw audio and answered. The harness oracle may lose the audio of a turn the window
    is about to drop (it allows that only for turns it is told were replaced); the tests assert the exact KV."""
    if cap is not None:
        for old in h.turns[: max(0, len(h.turns) + 1 - cap)]:
            old.replaced = True
    return _turn(h, 2)


def _four_turns(cap: int | None) -> tuple[Harness, list[list[bytes]], list[int | None]]:
    h = Harness(Params(max_span=500))
    h.session.cfg.max_audio_history_turns = cap
    heard: list[list[bytes]] = []
    ids: list[int | None] = []
    for _ in range(4):
        heard.append(_audio_turn(h, cap))
        ids.append(h.session.committed_turn_id)
        h.apply("stop", check=False)
    return h, heard, ids


def test_the_fourth_audio_turn_drops_the_oldest_whole_and_the_kv_follows() -> None:
    h, heard, ids = _four_turns(3)
    session, engine = h.session, h.engine
    # Turn 1 is gone, not turned into text: the text turn that came with the session stays, three audio turns follow.
    assert [t.user_text for t in session.history] == ["や", None, None, None]
    assert engine.audio_blocks()[:-1] == heard[1:], "the KV must hold exactly the audio of the three newest turns"
    assert engine.violations == [] and session.trace_tokens() == engine.expected_trace()
    # The audio cache agrees with the history: the dropped turn can no longer be rewritten, the kept ones still can.
    assert session.replace_user_audio_with_asr(ids[0], "さいしょ") is False
    assert session.replace_user_audio_with_asr(ids[1], "ふたつめ") is True
    assert session.trace_tokens() == engine.expected_trace() and engine.violations == []


def test_the_window_is_applied_when_the_turn_is_committed_not_one_turn_late() -> None:
    h = Harness(Params(max_span=500))
    h.session.cfg.max_audio_history_turns = 3
    for _ in range(3):
        _audio_turn(h, 3)
        h.apply("stop", check=False)
    assert sum(t.user_text is None for t in h.session.history) == 3
    _audio_turn(h, 3)  # the fourth reply is committed here
    assert sum(t.user_text is None for t in h.session.history) == 3
    assert h.engine.violations == [] and h.session.trace_tokens() == h.engine.expected_trace()


def test_without_a_window_every_audio_turn_stays() -> None:
    h, heard, _ids = _four_turns(None)
    assert [t.user_text for t in h.session.history] == ["や", None, None, None, None]
    assert h.engine.audio_blocks()[:-1] == heard


@pytest.mark.parametrize("cap", (1, 2, 5))
def test_the_window_holds_for_any_cap_over_a_long_walk(cap: int) -> None:
    h = Harness(Params(max_span=500))
    h.session.cfg.max_audio_history_turns = cap
    heard: list[list[bytes]] = []
    for _ in range(8):
        heard.append(_audio_turn(h, cap))
        h.apply("stop", check=False)
        assert sum(t.user_text is None for t in h.session.history) == min(cap, len(heard))
        assert h.engine.audio_blocks()[:-1] == heard[-cap:]
        assert h.engine.violations == [] and h.session.trace_tokens() == h.engine.expected_trace()


# ---------------------------------------------------------------------------
# Copy quarantine
# ---------------------------------------------------------------------------

LONG = "今日はいい天気ですね、散歩に行きましょう。"


def test_a_copy_of_a_recent_reply_enters_neither_history_nor_kv() -> None:
    engine, session = _session(quarantine_repeat_replies=True)
    _talk(engine, session, LONG, 1)
    assert session.committed_turn_id is not None
    _talk(engine, session, LONG, 2, stop=False)
    assert session.quarantined_turns == 1 and session.committed_turn_id is None
    assert [t.ai_text for t in session.history] == [LONG]
    assert engine.kv_text().count(LONG) == 1, "the copy was written into the KV"
    assert len(engine.audio_blocks()) == 2  # the first turn's audio and the live playback span
    _consistent(engine, session)
    # What was heard of the copy must not overwrite the turn before it.
    session.transition_playing_to_listening(spoken_prefix="今日は", triggered_by_yield=False)
    assert [t.ai_text for t in session.history] == [LONG] and "今日は、" not in engine.kv_text()
    _consistent(engine, session)
    _talk(engine, session, "お昼は何を食べましたか。", 3)
    assert [t.ai_text for t in session.history] == [LONG, "お昼は何を食べましたか。"]
    _consistent(engine, session)


def test_a_reply_that_is_close_enough_is_a_copy_too() -> None:
    near = LONG.replace("散歩", "お散")  # one swapped pair of characters
    assert difflib.SequenceMatcher(None, near, LONG, autojunk=False).ratio() >= 0.9
    engine, session = _session(quarantine_repeat_replies=True)
    _talk(engine, session, LONG, 1)
    _talk(engine, session, near, 2)
    assert session.quarantined_turns == 1 and [t.ai_text for t in session.history] == [LONG]
    _consistent(engine, session)


def test_a_different_reply_is_kept() -> None:
    engine, session = _session(quarantine_repeat_replies=True)
    _talk(engine, session, LONG, 1)
    _talk(engine, session, "最近は夜が早くて、すぐ眠くなります。", 2)
    assert session.quarantined_turns == 0 and len(session.history) == 2
    _consistent(engine, session)


@pytest.mark.parametrize("backchannel", ("はい。", "うん", "なるほど", "そうなの？"))
def test_a_short_backchannel_may_repeat(backchannel: str) -> None:
    """Four characters or fewer: `はい。` twice in a row is normal, not a loop."""
    engine, session = _session(quarantine_repeat_replies=True)
    for i in (1, 2, 3):
        _talk(engine, session, backchannel, i)
    assert session.quarantined_turns == 0 and len(session.history) == 3
    _consistent(engine, session)


def test_five_characters_is_where_copies_start_to_count() -> None:
    engine, session = _session(quarantine_repeat_replies=True)
    _talk(engine, session, "そうですね", 1)
    _talk(engine, session, "そうですね", 2)
    assert session.quarantined_turns == 1


def test_only_the_last_three_replies_are_compared() -> None:
    other = ["お昼は何を食べましたか。", "最近は夜が早くて眠いです。", "週末はどこかへ行きますか。"]
    engine, session = _session(quarantine_repeat_replies=True)
    for i, reply in enumerate([LONG, *other[:2]], start=1):
        _talk(engine, session, reply, i)
    _talk(engine, session, LONG, 4)  # three replies back: still a copy
    assert session.quarantined_turns == 1

    engine, session = _session(quarantine_repeat_replies=True)
    for i, reply in enumerate([LONG, *other], start=1):
        _talk(engine, session, reply, i)
    _talk(engine, session, LONG, 5)  # four turns back: it has left the window, so it is kept
    assert session.quarantined_turns == 0 and session.history[-1].ai_text == LONG
    _talk(engine, session, LONG, 6)  # but the one just kept is a copy
    assert session.quarantined_turns == 1
    _consistent(engine, session)


def test_the_quarantine_is_off_unless_it_is_asked_for() -> None:
    assert SessionConfig().quarantine_repeat_replies is False
    engine, session = _session()
    _talk(engine, session, LONG, 1)
    _talk(engine, session, LONG, 2)
    assert session.quarantined_turns == 0 and [t.ai_text for t in session.history] == [LONG, LONG]


@pytest.mark.parametrize(
    "text,recent,expected",
    (
        (LONG, [LONG], True),
        ("今日は、いい天気ですね！散歩に行きましょう", [LONG], True),  # spaces and punctuation do not count
        (LONG, ["全く違う内容の返事です。", LONG], True),
        (LONG, ["全く違う内容の返事です。"], False),
        (LONG, [], False),
        ("はい。", ["はい。"], False),
        ("うんうん", ["うんうん"], False),
        ("そうですね", ["そうですね"], True),
        ("そうですね。", ["、そうですね"], True),  # 5 characters once the marks are dropped
        (LONG, ["a", LONG, "b", "c", "d"], False),  # only the last 3
    ),
)
def test_is_repeat_reply(text: str, recent: list[str], expected: bool) -> None:
    assert is_repeat_reply(text, recent) is expected


def test_is_repeat_reply_threshold_is_inclusive_at_point_nine() -> None:
    base = "あいうえおかきくけこさしすせそたちつてと"  # 20 characters
    ninety = base[:6] + "ん" + base[7:13] + "ん" + base[14:]  # two substitutions: ratio 2 * 18 / 40
    eighty_five = ninety[:15] + "ん" + ninety[16:]  # a third one
    assert difflib.SequenceMatcher(None, ninety, base, autojunk=False).ratio() == pytest.approx(0.9)
    assert difflib.SequenceMatcher(None, eighty_five, base, autojunk=False).ratio() < 0.9
    assert is_repeat_reply(ninety, [base]) is True
    assert is_repeat_reply(eighty_five, [base]) is False


# ---------------------------------------------------------------------------
# What the server starts with
# ---------------------------------------------------------------------------


def test_serving_defaults_are_the_measured_ones() -> None:
    assert SERVING_SESSION_DEFAULTS == {
        "max_audio_history_turns": 3, "quarantine_repeat_replies": True, "max_voice_tokens": 512
    }
    cfg = build_session_config(parse_args(ARGV), serving=True)
    assert (cfg.max_audio_history_turns, cfg.quarantine_repeat_replies, cfg.cross_turn_repeat_penalty) == (3, True, True)
    assert cfg.presence_penalty == 0.0 and cfg.quarantine_escape_replies is True


def test_a_session_built_without_the_server_keeps_every_turn_and_reply() -> None:
    cfg = build_session_config(parse_args(ARGV))
    assert cfg == SessionConfig()
    assert (cfg.max_audio_history_turns, cfg.quarantine_repeat_replies, cfg.cross_turn_repeat_penalty) == (None, False, True)


@pytest.mark.parametrize(
    "flags,field,expected",
    (
        (["--max-audio-history-turns", "5"], "max_audio_history_turns", 5),
        (["--max-audio-history-turns", "0"], "max_audio_history_turns", None),
        (["--no-quarantine-repeat"], "quarantine_repeat_replies", False),
        (["--no-cross-turn-repeat-penalty"], "cross_turn_repeat_penalty", False),
        (["--presence-penalty", "0.3"], "presence_penalty", 0.3),
    ),
)
def test_command_line_overrides_the_serving_defaults(flags: list[str], field: str, expected: object) -> None:
    cfg = build_session_config(parse_args(ARGV + flags), serving=True)
    assert getattr(cfg, field) == expected


def test_main_builds_the_session_with_the_serving_defaults() -> None:
    """`main` is the only place the server starts from; it must ask for `serving=True`."""
    tree = ast.parse((V09_ROOT / "src" / "tofu_duplex" / "server.py").read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "build_session_config"
    ]
    assert len(calls) == 1
    serving = [k.value for k in calls[0].keywords if k.arg == "serving"]
    assert len(serving) == 1 and isinstance(serving[0], ast.Constant) and serving[0].value is True
