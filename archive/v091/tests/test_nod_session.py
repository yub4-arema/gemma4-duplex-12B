"""How `DuplexSession` turns the nod head's value into `ProbeResult.nod` (`v091/docs/04-nod.md` section 2).

The probe is `NodProbe`: it answers the nod head from the pitch of the newest frame, so a test picks the value of
a tick (`u`nder / `o`ver / `e`xactly the threshold / `n`an) and, with the level, the listening decision of the same
tick. The expected answers come from `expected_nods` below, a model written from the spec alone.
"""

from __future__ import annotations

from dataclasses import fields
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from option_c_fakes import NodProbe, OptionCEngine, nod_pcm, readout_bundle  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK  # noqa: E402
from tofu_duplex.session import DuplexSession, ProbeResult, SessionConfig  # noqa: E402

ACTS = {"I": ACT_IDLE, "L": ACT_LISTEN, "S": ACT_SPEAK}
OVER = {"u": False, "o": True, "e": True, "n": False}  # `e` is exactly the threshold: "at or above" counts
TICK = 6  # frames per 240 ms step


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return readout_bundle(tmp_path_factory.mktemp("readout"))


def _session(bundle: Path, probe: OptionCProbe | None = None, **cfg: object) -> tuple[OptionCEngine, DuplexSession, NodProbe]:
    probe = probe or NodProbe(bundle)
    engine = OptionCEngine()
    base = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0, **cfg})
    session = DuplexSession(engine, system_text="固定", cfg=base, probe=probe)
    session.start()
    return engine, session, probe


def _tick(session: DuplexSession, symbol: str, frames: int = TICK) -> ProbeResult:
    res = session.step_audio(nod_pcm(ACTS[symbol[0]], symbol[1], frames))
    assert res is not None
    return res


def _nods(session: DuplexSession, symbols: str) -> list[bool]:
    return [_tick(session, s).nod for s in symbols.split()]


# --------------------------------------------------------------------------- reference model
def expected_nods(symbols: list[str], speak_confirm: int = 1, lookback: int = 12) -> list[tuple[int, bool]] | None:
    """`[(returned decision, nod)]` of listening ticks given as `<act><value>`; `None` once a reply was sealed before the end."""
    out: list[tuple[int, bool]] = []
    latched, speak_run, prev_over = False, 0, None
    for i, sym in enumerate(symbols):
        act, over = sym[0], OVER[sym[1]]
        dropped = False
        if act == "L":
            decision, latched, speak_run = ACT_LISTEN, True, 0
        elif act == "I":
            speak_run = 0
            decision, dropped = (ACT_LISTEN, False) if latched else (ACT_IDLE, True)
        else:
            speak_run += 1
            decision = ACT_LISTEN if speak_run < speak_confirm else ACT_SPEAK
        nod = decision == ACT_LISTEN and over and not prev_over  # `not None` and `not False` both mean "none or under"
        out.append((decision, nod))
        prev_over = over
        if dropped:  # the span is opened again and the kept audio heard again: its last tick is the one just made
            prev_over = over if lookback > 0 else None
        if decision == ACT_SPEAK and i < len(symbols) - 1:
            return None
    return out


def _sequences(speak_confirm: int, depth: int) -> list[list[str]]:
    symbols = [a + v for a in "IL" for v in "uoen"] + [a + v for a in "S" for v in "uoen"]
    found: list[list[str]] = []
    for n in range(1, depth + 1):
        for seq in product(symbols, repeat=n):
            if expected_nods(list(seq), speak_confirm) is not None:
                found.append(list(seq))
    return found


# --------------------------------------------------------------------------- the result
def test_a_probe_result_carries_a_nod_that_is_false_unless_set() -> None:
    by_name = {f.name: f for f in fields(ProbeResult)}
    assert "nod" in by_name and by_name["nod"].default is False
    assert ProbeResult(ACT_LISTEN, ACT_LISTEN, {}).nod is False


def test_a_bundle_without_a_nod_head_never_nods_and_is_never_asked(bundle: Path) -> None:
    engine, session, probe = _session(bundle, probe=OptionCProbe(bundle))
    assert [_tick(session, s).nod for s in ("Lo", "Lu", "Lo", "Io")] == [False] * 4


# --------------------------------------------------------------------------- the rule, small cases
@pytest.mark.parametrize(
    "ticks, want",
    (
        ("Lu", [False]),
        ("Lo", [True]),  # no tick before it
        ("Le", [True]),  # exactly the threshold is "at or above"
        ("Ln", [False]),
        ("Lo Lo Lo", [True, False, False]),  # a value that stays high nods once
        ("Lo Lu Lo", [True, False, True]),  # one tick under is enough: no minimum gap
        ("Lo Ln Lo", [True, False, True]),  # nan counts as under
        ("Le Le Lu Le", [True, False, False, True]),
        ("Lu Lo Lu Lo Lu Lo", [False, True, False, True, False, True]),
    ),
)
def test_a_listening_tick_nods_once_when_the_value_reaches_the_threshold(bundle: Path, ticks: str, want: list[bool]) -> None:
    _, session, _ = _session(bundle)
    assert _nods(session, ticks) == want


def test_the_threshold_is_the_probes_own_not_a_constant(bundle: Path) -> None:
    _, session, _ = _session(bundle, probe=NodProbe(bundle, threshold=0.8))
    assert _nods(session, "Lo Le") == [False, False]  # 0.75 and 0.5 are under 0.8
    _, session, _ = _session(bundle, probe=NodProbe(bundle, threshold=0.75))
    assert _nods(session, "Lu Lo") == [False, True]  # 0.75 is exactly the threshold


def test_only_a_listen_decision_nods(bundle: Path) -> None:
    _, session, _ = _session(bundle)
    assert _tick(session, "Lu").nod is False
    res = _tick(session, "So")  # speak: the span is sealed and a reply starts: that is not a nod
    assert (res.decision, res.nod) == (ACT_SPEAK, False)


def test_an_idle_answer_that_is_kept_as_listen_still_counts_for_the_nod(bundle: Path) -> None:
    _, session, _ = _session(bundle)
    assert [(r.decision, r.nod) for r in (_tick(session, s) for s in ("Lu", "Io"))] == [(ACT_LISTEN, False), (ACT_LISTEN, True)]


def test_an_unconfirmed_speak_returns_listen_and_may_nod(bundle: Path) -> None:
    _, session, _ = _session(bundle, speak_confirm_ticks=2)
    first = _tick(session, "So")
    assert (first.decision, first.raw_decision, first.nod) == (ACT_LISTEN, ACT_SPEAK, True)


# --------------------------------------------------------------------------- every short sequence
@pytest.mark.parametrize("speak_confirm, lookback, depth", ((1, 12, 3), (1, 0, 3), (2, 12, 3)))
def test_every_short_sequence_matches_the_reference_model(bundle: Path, speak_confirm: int, lookback: int, depth: int) -> None:
    bad: list[str] = []
    for seq in _sequences(speak_confirm, depth):
        want = expected_nods(seq, speak_confirm, lookback)
        _, session, probe = _session(bundle, speak_confirm_ticks=speak_confirm, idle_lookback_frames=lookback)
        got = [(r.decision, r.nod) for r in (_tick(session, s) for s in seq)]
        if got != want:
            bad.append(f"{' '.join(seq)}: got {got} want {want}")
        listening, nod = probe.frames_of("step:listening"), probe.frames_of("nod")
        if len(listening) != len(nod) or any(not np.array_equal(a, b) for a, b in zip(listening, nod)):
            bad.append(f"{' '.join(seq)}: the nod head did not hear what the listening head heard")
    assert not bad, f"{len(bad)} sequences differ, first: {bad[:3]}"


def test_idle_before_any_speech_then_over_nods_only_if_nothing_was_heard_again(bundle: Path) -> None:
    # The dropped idle tick is heard again from the kept lead-in, so its value is the "previous" one.
    _, session, _ = _session(bundle)
    first = _tick(session, "Io")
    assert (first.decision, first.dropped_idle, first.nod) == (ACT_IDLE, True, False)
    assert _tick(session, "Lo").nod is False
    # With no lead-in kept there is nothing heard again, so the span starts with no previous tick.
    _, session, _ = _session(bundle, idle_lookback_frames=0)
    assert _tick(session, "Io").dropped_idle is True
    assert _tick(session, "Lo").nod is True


# --------------------------------------------------------------------------- what the nod head hears
def test_the_nod_head_hears_each_tick_once_with_the_same_frames_as_the_listening_head(bundle: Path) -> None:
    _, session, probe = _session(bundle)
    for s in ("Lu", "Lo", "Io"):
        _tick(session, s)
    listening, nod = probe.frames_of("step:listening"), probe.frames_of("nod")
    assert len(nod) == 3 and all(f.shape == (TICK, 8) for f in nod)
    assert all(np.array_equal(a, b) for a, b in zip(listening, nod)) and len(listening) == 3


def test_the_nod_head_hears_the_same_split_as_the_listening_head(bundle: Path) -> None:
    _, session, probe = _session(bundle, step_frames=2)
    session.step_audio(nod_pcm(ACT_LISTEN, "o", 7))  # ticks of 1, 2, 2, 2 frames, the newest tick last
    listening, nod = probe.frames_of("step:listening"), probe.frames_of("nod")
    assert [f.shape[0] for f in nod] == [1, 2, 2, 2] == [f.shape[0] for f in listening]
    assert all(np.array_equal(a, b) for a, b in zip(listening, nod))


def test_the_nod_head_hears_the_lead_in_again_when_an_idle_span_is_opened_again(bundle: Path) -> None:
    _, session, probe = _session(bundle)
    for s in ("Iu", "Iu"):
        _tick(session, s)
    listening, nod = probe.frames_of("step:listening"), probe.frames_of("nod")
    assert len(nod) == len(listening) > 2  # two live ticks and the kept lead-in each time
    assert all(np.array_equal(a, b) for a, b in zip(listening, nod))


def test_the_nod_head_is_not_asked_during_generation_or_playback(bundle: Path) -> None:
    engine, session, probe = _session(bundle)
    sealed = _tick(session, "So")
    assert sealed.decision == ACT_SPEAK
    before = len(probe.frames_of("nod"))
    engine.say("こんにちは。元気ですか。")
    pending = [nod_pcm(ACT_LISTEN, "o")]
    reply = session.generate_reply(pop_incoming_pcm=lambda: pending.pop() if pending else None)
    assert reply.interrupted is False and not pending  # the mid-reply probe really ran
    assert len(probe.frames_of("nod")) == before
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=sealed.audio_tokens_in_turn, ai_text=reply.text)
    for s in ("Io", "Io"):
        res = _tick(session, s)
        assert res.nod is False
    assert len(probe.frames_of("nod")) == before
    assert len(probe.frames_of("step:playing")) >= 3


# --------------------------------------------------------------------------- spans opened again
def test_a_new_turn_after_a_reply_starts_with_no_previous_tick(bundle: Path) -> None:
    engine, session, _ = _session(bundle)
    sealed = _tick(session, "So")
    engine.say("はい。")
    reply = session.generate_reply()
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=sealed.audio_tokens_in_turn, ai_text=reply.text)
    assert _tick(session, "Io").nod is False  # playback: no nod
    session.transition_playing_to_listening(spoken_prefix=reply.text, triggered_by_yield=False)
    assert _nods(session, "Lo Lo") == [True, False]


def test_a_restarted_session_starts_with_no_previous_tick(bundle: Path) -> None:
    _, session, _ = _session(bundle)
    assert _nods(session, "Lo Lo") == [True, False]
    session.start()
    assert _nods(session, "Lo") == [True]


def test_a_value_that_stays_over_after_a_dropped_idle_span_does_not_nod_again_but_a_new_dip_does(bundle: Path) -> None:
    _, session, _ = _session(bundle)
    assert [r.nod for r in (_tick(session, s) for s in ("Io", "Io", "Iu", "Lo"))] == [False, False, False, True]


@pytest.mark.parametrize("ticks, want", (("Lu Lo", False), ("Lo Lu", True), ("Lo Ln", True)))
def test_rebuilding_a_long_span_nods_never_and_keeps_the_last_kept_tick_as_the_previous_one(
    bundle: Path, ticks: str, want: bool
) -> None:
    _, session, probe = _session(bundle)
    results = [_tick(session, s) for s in ticks.split()]
    nods_before = len(probe.frames_of("nod"))
    assert session.forget_oldest_span_audio(TICK) is True  # only the newest tick is left
    kept = probe.frames_of("nod")[nods_before:]
    assert len(kept) == 1 and np.array_equal(kept[0], probe.frames_of("step:listening")[-1])
    assert _tick(session, "Lo").nod is want
    assert results[-1].nod is (ticks.split()[-1][1] == "o")


def test_rebuilding_keeps_a_value_that_is_over_as_the_previous_one_so_the_next_over_does_not_nod(bundle: Path) -> None:
    _, session, _ = _session(bundle)
    _nods(session, "Lu Lo")
    assert session.forget_oldest_span_audio(TICK) is True
    assert _nods(session, "Lo Lu Lo") == [False, False, True]


@pytest.mark.parametrize("ticks, want", (("Lu Lo", False), ("Lo Lu", True)))
def test_a_text_turn_puts_the_previous_value_back_with_the_audio(bundle: Path, ticks: str, want: bool) -> None:
    engine, session, probe = _session(bundle)
    _nods(session, ticks)
    engine.say("はい。")
    session.generate_text_turn("コメント")
    listening, nod = probe.frames_of("step:listening"), probe.frames_of("nod")
    assert len(listening) == len(nod) and all(np.array_equal(a, b) for a, b in zip(listening, nod))
    assert _tick(session, "Lo").nod is want


# --------------------------------------------------------------------------- nan for ever
def test_a_nod_head_that_answers_nan_every_time_never_nods_and_changes_nothing(bundle: Path) -> None:
    script = ("Iu", "Lo", "Lo", "Iu", "Lu", "Io", "So")
    _, quiet, _ = _session(bundle, probe=OptionCProbe(bundle))
    _, nan, probe = _session(bundle, probe=NodProbe(bundle, value_of=lambda frames: float("nan")))
    for s in script:
        a, b = _tick(quiet, s), _tick(nan, s)
        assert (b.decision, b.raw_decision, b.dropped_idle, b.audio_tokens_in_turn, b.logits_summary) == (
            a.decision, a.raw_decision, a.dropped_idle, a.audio_tokens_in_turn, a.logits_summary,
        )  # fmt: skip
        assert b.nod is False
    assert len(probe.frames_of("nod")) > 0


# --------------------------------------------------------------------------- the head must change nothing else
from collections import deque  # noqa: E402
import hashlib  # noqa: E402

from fsm_harness import Params  # noqa: E402
from option_c_fakes import (  # noqa: E402
    OptionCHarness,
    RecordingEngine,
    nod_member,
    random_member,
    readout_member,
    write_bundle,
)


def _scrambled_value(emb_frames: np.ndarray) -> float:
    """A value that looks random but is a function of the newest frame: some nan, some under, some over 0.5."""
    x = (float(emb_frames[-1][6]) * 1000.0) % 1.0
    return float("nan") if x > 0.85 else x


def _always_nan(emb_frames: np.ndarray) -> float:
    return float("nan")


def _snapshot(h: OptionCHarness) -> tuple:
    s = h.session
    return (
        s.playing,
        s.speech_seen_in_span,
        repr(s.history),
        hashlib.sha1(np.ascontiguousarray(s.listening_pcm()).tobytes()).hexdigest(),
        list(h.engine.slots),
        list(h.engine.call_log),
    )


def _result_view(res: ProbeResult | None) -> tuple | None:
    if res is None:
        return None
    return (res.decision, res.raw_decision, res.logits_summary, res.dropped_idle, res.audio_tokens_in_turn)


def _lockstep(bundle: Path, nodding, plain, params: Params, depth: int = 9) -> int:
    """Walk every reachable state of the coupled FSM with and without the nod head; return how many ticks nodded."""

    def replay(path: tuple[str, ...], factory) -> OptionCHarness:
        h = OptionCHarness(params, bundle=bundle, probe_factory=factory, engine_cls=RecordingEngine)
        for action in path:
            h.apply(action, check=False)
        return h

    def same(a: OptionCHarness, b: OptionCHarness, path: tuple[str, ...]) -> None:
        assert [_result_view(r) for r in a.results] == [_result_view(r) for r in b.results], path
        assert _snapshot(a) == _snapshot(b), f"state or engine calls differ after {path}"

    nods = 0
    start = replay((), plain)
    seen = {start.ref}
    queue: deque[tuple[str, ...]] = deque([()])
    while queue:
        path = queue.popleft()
        if len(path) >= depth:
            continue
        for action in replay(path, plain).actions():
            a, b = replay(path, nodding), replay(path, plain)
            a.apply(action, check=False)
            b.apply(action, check=False)
            same(a, b, path + (action,))
            nods += sum(bool(getattr(r, "nod", False)) for r in a.results)
            assert not any(getattr(r, "nod", False) for r in b.results)
            if b.ref not in seen:
                seen.add(b.ref)
                queue.append(path + (action,))
    return nods


_PARAMS = (Params(frames_per_tick=2, max_span=3), Params(onset=2, speak=2, yield_=2, frames_per_tick=2, max_span=3, lookback=1))


@pytest.mark.parametrize("params", _PARAMS, ids=("confirm1", "confirm2"))
def test_a_nod_head_changes_nothing_else_over_the_coupled_state_space(bundle: Path, params: Params) -> None:
    nods = _lockstep(bundle, lambda b: NodProbe(b, value_of=_scrambled_value), OptionCProbe, params)
    assert nods > 0, "no tick nodded: the comparison would prove nothing"


@pytest.mark.parametrize("params", _PARAMS, ids=("confirm1", "confirm2"))
def test_a_nod_head_that_answers_nan_every_time_changes_nothing_else(bundle: Path, params: Params) -> None:
    assert _lockstep(bundle, lambda b: NodProbe(b, value_of=_always_nan), OptionCProbe, params) == 0


def test_a_bundle_with_a_real_nod_head_equals_the_same_bundle_without_it(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    listening = [readout_member(), random_member(rng, "gru", out_scale=0.6)]
    playing = [readout_member(), random_member(rng, "tcn", out_scale=0.6)]
    head = [nod_member(rng, "gru", out_scale=2.0), nod_member(rng, "mlp", out_scale=2.0)]
    kw = {"logit_ema_alpha_listening": 0.6, "logit_ema_alpha_playing": 0.6}
    with_head = write_bundle(tmp_path / "with", listening, playing, nod=head, nod_threshold=0.0, **kw)
    without = write_bundle(tmp_path / "without", listening, playing, **kw)
    params = Params(frames_per_tick=2, max_span=3)

    def replay(path: tuple[str, ...], bundle: Path) -> OptionCHarness:
        h = OptionCHarness(params, bundle=bundle, engine_cls=RecordingEngine)
        for action in path:
            h.apply(action, check=False)
        return h

    # Random walks are enough here: the enumeration above covers the state space, this covers real streaming state.
    for seed in range(4):
        walk = np.random.default_rng(seed)
        a, b = replay((), with_head), replay((), without)
        for _ in range(120):
            actions = a.actions()
            action = actions[int(walk.integers(len(actions)))]
            a.apply(action, check=False)
            b.apply(action, check=False)
            assert [_result_view(r) for r in a.results] == [_result_view(r) for r in b.results]
            assert _snapshot(a) == _snapshot(b)
        assert a.session.probe.nod_threshold == 0.0 and b.session.probe.nod_threshold is None


# --------------------------------------------------------------------------- one step_audio, several ticks
def _chunks(values: str, act: str = "L", frames: int = 2) -> np.ndarray:
    return np.concatenate([nod_pcm(ACTS[act], v, frames) for v in values])


def test_a_step_that_holds_several_ticks_nods_by_its_last_tick_and_the_one_before(bundle: Path) -> None:
    bad = []
    for values in ("".join(v) for v in product("uoen", repeat=3)):
        _, session, probe = _session(bundle, step_frames=2)
        res = session.step_audio(_chunks(values))
        assert res is not None and len(probe.frames_of("nod")) == 3
        want = OVER[values[2]] and not OVER[values[1]]
        if res.nod is not want:
            bad.append((values, res.nod, want))
        follow = _tick(session, "Lo", frames=2)  # its previous tick is the last one of that step
        if follow.nod is not (not OVER[values[2]]):
            bad.append((values, "next", follow.nod))
    assert not bad, bad[:4]


def test_a_step_that_starts_with_an_over_tick_after_an_over_step_does_not_nod(bundle: Path) -> None:
    _, session, _ = _session(bundle, step_frames=2)
    assert session.step_audio(_chunks("o")).nod is True
    assert session.step_audio(_chunks("uo")).nod is True  # under, then over: the earlier over is not its previous tick
    assert session.step_audio(_chunks("oo")).nod is False


# --------------------------------------------------------------------------- a listening value that is not finite
def _scripted(values: list[float]):
    queue = list(values)
    return lambda frames: queue.pop(0)


def test_a_tick_whose_listening_scores_are_not_finite_never_nods_and_forgets_the_previous_tick(bundle: Path) -> None:
    probe = NodProbe(bundle, value_of=_scripted([0.25, 0.75, 0.75, 0.75]))  # under, over, over, over
    engine, session, _ = _session(bundle, probe=probe)
    assert _tick(session, "Ln").nod is False  # speech is now heard
    engine.nonfinite = True
    broken = _tick(session, "Lu")
    assert broken.decision == ACT_LISTEN and broken.nod is False  # under -> over would nod, but the scores are void
    engine.nonfinite = False
    assert _tick(session, "Lu").nod is True  # no previous tick any more, though the broken tick was over
    assert _tick(session, "Lu").nod is False


# --------------------------------------------------------------------------- speech carried over the end of a playback
@pytest.mark.parametrize("carried, want", (("o", False), ("u", True)))
def test_speech_carried_over_from_playback_sets_the_previous_tick_without_nodding(bundle: Path, carried: str, want: bool) -> None:
    engine, session, probe = _session(bundle)
    sealed = _tick(session, "So")
    engine.say("はい。")
    reply = session.generate_reply()
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=sealed.audio_tokens_in_turn, ai_text=reply.text)
    heard = _tick(session, "L" + carried)  # the user talks over the end of the playback
    assert heard.nod is False
    before = len(probe.frames_of("nod"))
    assert session.transition_playing_to_listening(spoken_prefix=reply.text, triggered_by_yield=False) > 0
    again = probe.frames_of("nod")[before:]
    assert again and all(np.array_equal(a, b) for a, b in zip(again, probe.frames_of("step:listening")[-len(again):]))
    assert _tick(session, "Lo").nod is want
