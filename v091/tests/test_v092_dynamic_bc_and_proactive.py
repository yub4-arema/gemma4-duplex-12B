"""Auditor tests for v0.9.2: live dynamic backchannel, proactive initiative cap, server gates, bundle and UI.

Owned by the Auditor (AGENTS.md, Maker/Auditor separation). Deterministic, no GPU, no xfail:
a real gap in `v091/src/` is a failing test, not a skipped one.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_backchannel_head import constant_bc_member, tone, write_bundle  # noqa: E402
from test_server_backchannel import (  # noqa: E402
    ServerBcEngine,
    _bc_probe,
    _listen_chunk,
    _silent_chunk,
    _speak_chunk,
    _start,
    _until,
    _quiet_listen_chunk,
    _assert_no_backchannel_before,
)
from tofu_duplex.probe import OptionCProbe  # noqa: E402
from tofu_duplex.proactive import (  # noqa: E402
    BACKCHANNEL_INLINE_HINT,
    ProactiveConfig,
    ProactiveController,
    build_backchannel_inline_hint,
    clean_backchannel_phrase,
)
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, TURN_END  # noqa: E402
from tofu_duplex.server import GuardConfig, build_proactive_config, create_app, parse_args  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

SRC = ROOT / "src" / "tofu_duplex"
BUNDLES = ROOT / "work" / "probe_bundles"
V092_BUNDLE = BUNDLES / "v092_duplex_12b"
PARENT_BUNDLE = BUNDLES / "v091_p2b_v2strict_t075_a085_m5_c12_k1"
PARENT_WEIGHTS_SHA256 = "00af1f49b3181f339f83c7e3a39b99e9ade5e91a858a006d67e83a86cfc82ac4"


# ---------------------------------------------------------------------------
# 1. clean_backchannel_phrase / build_backchannel_inline_hint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("なるほど", "なるほど"),
        ("「うん」", "うん"),
        ('"へえ"', "へえ"),
        ("（うんうん）", "うんうん"),
        ("\n\nうん\n説明文です", "うん"),
        ("   いいね   ", "いいね"),
        ("[motion:nod]うん", "うん"),
        ("[expr:smile]へえ！", "へえ！"),
        ("[motion:nod][expr:smile]うん。", "うん。"),
        ("すごい！本当に。", "すごい！"),
        ("やった。すごいね", "やった。"),
        ("まじで!ほんと", "まじで!"),
        ("「うん」。", "うん。"),
        ("あ" * 20, "あ" * 20),  # no default max_chars cap
        ("うんうん、スマートフォンですね。", "うんうん、スマートフォンですね。"),
        ("えっ、30キロ地点ですか。", "えっ、30キロ地点ですか。"),
        ("ん", "ん"),
    ],
)
def test_clean_accepts_and_normalises_safe_phrases(raw: str, expected: str) -> None:
    assert clean_backchannel_phrase(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "\n\n",
        "「」",
        "。",
        "[skip]",
        "[motion:nod][skip]",
        "[うん]",
        "本当？",
        "本当?",
        "行きますか",
        "でしょうか",
        "そうかな",
        "そうかしら",
        "そうですかね",
        "何ですか",
        "それだけですか",
        "どうですか",
        "相槌指示です",
        "システム指示に従う",
    ],
)
def test_clean_rejects_questions_leakage_skip_and_overlength(raw: str) -> None:
    assert clean_backchannel_phrase(raw) == ""


def test_clean_rejects_question_endings_even_after_a_terminator() -> None:
    # The first sentence is kept, and it is a question: the whole phrase must be rejected.
    assert clean_backchannel_phrase("そうかな。違う") == ""
    assert clean_backchannel_phrase("何ですか。はい") == ""


def test_clean_custom_max_chars_is_respected() -> None:
    assert clean_backchannel_phrase("ああああ", max_chars=4) == "ああああ"
    assert clean_backchannel_phrase("ああああああ", max_chars=4) == ""


@pytest.mark.parametrize(
    ("recent", "candidate"),
    [
        (("なるほど、すごいですね。",), "すごいですね。"),  # leading filler stripped on the recent side
        (("すごいね",), "すごいねー"),  # long-vowel mark ignored
        (("うん",), "うん。"),  # exact repeat with terminator
        (("うんうん",), "うん"),  # filler-only variants share a nucleus
    ],
)
def test_clean_rejects_exact_and_near_repeats(recent: tuple[str, ...], candidate: str) -> None:
    assert clean_backchannel_phrase(candidate, recent_phrases=recent) == ""


def test_clean_keeps_distinct_phrases_when_recent_differs() -> None:
    assert clean_backchannel_phrase("へえ", recent_phrases=("うん",)) == "へえ"
    assert (
        clean_backchannel_phrase("なるほど、わかりました", recent_phrases=("なるほど、すごいですね。",))
        == "なるほど、わかりました"
    )


def test_clean_allows_single_char_and_long_phrases_by_default() -> None:
    assert clean_backchannel_phrase("ん") == "ん"
    assert clean_backchannel_phrase("あ" * 24) == "あ" * 24
    assert clean_backchannel_phrase("ん", min_chars=2) == ""
    assert clean_backchannel_phrase("あ" * 15, max_chars=14) == ""


def test_inline_hint_without_recent_is_the_base_hint() -> None:
    assert build_backchannel_inline_hint() == BACKCHANNEL_INLINE_HINT
    assert build_backchannel_inline_hint(("", "   ")) == BACKCHANNEL_INLINE_HINT


def test_inline_hint_lists_at_most_three_latest_phrases_cleanly() -> None:
    hint = build_backchannel_inline_hint(("うん", " へえ ", "", "なるほど", "わあ"))
    assert hint.startswith(BACKCHANNEL_INLINE_HINT)
    assert hint.endswith("直前に使った「へえ」、「なるほど」、「わあ」と同じ表現は避けてください。")
    assert "直前に使った「うん」" not in hint
    assert "「 " not in hint and " 」" not in hint  # whitespace stripped


# ---------------------------------------------------------------------------
# 2. DuplexSession.generate_live_backchannel: FSM and rollback invariants
# ---------------------------------------------------------------------------


def _opt_c_session(tmp_path: Path, name: str, engine: ServerBcEngine | None = None) -> tuple[DuplexSession, ServerBcEngine]:
    engine = engine or ServerBcEngine()
    probe = _bc_probe(tmp_path / name, name="bundle")
    cfg = SessionConfig(**probe.session_config_overrides())
    cfg.temperature = 0.0
    sess = DuplexSession(engine, system_text="固定", history=[], cfg=cfg, seed=1, probe=probe)
    sess.start(playing=False)
    return sess, engine


def _state(sess: DuplexSession, engine) -> dict:
    return {
        "cur_pos": engine.cur_pos,
        "trace": sess.trace_tokens(),
        "in_audio_span": engine.in_audio_span,
        "audio_span_tokens": engine.audio_span_tokens,
        "speech_seen": sess.speech_seen_in_span,
        "playing": sess.playing,
        "listening": sess.listening_pcm().copy(),
    }


def _assert_same_state(a: dict, b: dict) -> None:
    for key in a:
        if key == "listening":
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        else:
            assert a[key] == b[key], key


def _decision_row(out) -> tuple:
    assert out is not None
    return (
        out.decision,
        out.raw_decision,
        out.dropped_idle,
        out.speak_held,
        out.backchannel,
        round(float(out.backchannel_prob), 9),
        out.audio_tokens_in_turn,
    )


SCRIPT_TICKS = [
    tone(ACT_LISTEN, bc_high=True),
    tone(ACT_LISTEN, bc_high=True),
    tone(ACT_LISTEN),
    tone(ACT_IDLE),
    tone(ACT_LISTEN, bc_high=True),
    tone(ACT_LISTEN, bc_high=True),
    tone(ACT_IDLE),
    tone(ACT_IDLE),
    tone(ACT_LISTEN, bc_high=True),
]


def test_option_c_generate_returns_context_phrase_and_restores_state_exactly(tmp_path: Path) -> None:
    sess, engine = _opt_c_session(tmp_path, "rollback")
    for _ in range(3):
        sess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True)
    before = _state(sess, engine)

    engine.generation.clear()
    engine.say("パネルの搬入だね。")
    res = sess.generate_live_backchannel(recent_phrases=())

    assert res.text == "パネルの搬入だね。"
    assert res.raw_text == res.text
    assert res.dynamic is True
    assert res.latency_ms >= 0.0
    _assert_same_state(before, _state(sess, engine))


def test_option_c_generate_leaves_all_future_decisions_identical_to_untouched_twin(tmp_path: Path) -> None:
    a, ea = _opt_c_session(tmp_path, "twin-a")
    b, eb = _opt_c_session(tmp_path, "twin-b")
    generate_after = {2: "なるほど、そうなんですね。", 5: "パネルの搬入だね。"}
    recent: list[str] = []
    for i, chunk in enumerate(SCRIPT_TICKS):
        if i in generate_after:
            before = _state(a, ea)
            ea.generation.clear()
            ea.say(generate_after[i])
            res = a.generate_live_backchannel(recent_phrases=tuple(recent))
            assert res.text, f"generation at tick {i} unexpectedly rejected"
            recent.append(res.text)
            _assert_same_state(before, _state(a, ea))
        assert _decision_row(a.step_audio(chunk, auto=True)) == _decision_row(b.step_audio(chunk, auto=True)), i
        _assert_same_state(_state(a, ea), _state(b, eb))


def test_control_token_mode_generate_works_and_restores_state(tmp_path: Path) -> None:
    engine = ServerBcEngine()
    cfg = SessionConfig()
    cfg.temperature = 0.0
    sess = DuplexSession(engine, system_text="固定", history=[], cfg=cfg, seed=1, probe=None)
    sess.start(playing=False)
    before = _state(sess, engine)

    engine.generation.clear()
    engine.say("ほんとだね。")
    res = sess.generate_live_backchannel(recent_phrases=())
    assert res.text == "ほんとだね。"
    assert res.dynamic is True
    _assert_same_state(before, _state(sess, engine))


class DecisionDefaultEngine(ServerBcEngine):
    """Control-token engine whose logits default to ACT_LISTEN when no scripted token is queued.

    Why: with TURN_END as the default, every decision logit ties and `pick_decision` returns ACT_SPEAK,
    which seals the span and makes the next tick a harness error rather than a session behaviour.
    """

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        if compute_last_logits and tokens and not self.generation:
            self.generation.append(ACT_LISTEN)
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)


def test_control_token_mode_twin_decisions_match_after_generate(tmp_path: Path) -> None:
    def make() -> tuple[DuplexSession, ServerBcEngine]:
        engine = DecisionDefaultEngine()
        cfg = SessionConfig()
        cfg.temperature = 0.0
        sess = DuplexSession(engine, system_text="固定", history=[], cfg=cfg, seed=1, probe=None)
        sess.start(playing=False)
        return sess, engine

    a, ea = make()
    b, eb = make()
    before = _state(a, ea)
    res = a.generate_live_backchannel(recent_phrases=())
    assert res.text == ""  # no scripted phrase: the generation is empty after rejection
    _assert_same_state(before, _state(a, ea))
    for i, chunk in enumerate(SCRIPT_TICKS[:5]):
        assert _decision_row(a.step_audio(chunk, auto=True)) == _decision_row(b.step_audio(chunk, auto=True)), i
        _assert_same_state(_state(a, ea), _state(b, eb))


def test_generate_refuses_when_playing_or_span_closed_without_mutating(tmp_path: Path) -> None:
    sess, engine = _opt_c_session(tmp_path, "refuse")
    sess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True)
    engine.close_audio_span([], compute_last_logits=False)  # public engine API: the span is now closed
    before = _state(sess, engine)
    with pytest.raises(RuntimeError, match="Audio span must be open"):
        sess.generate_live_backchannel()
    _assert_same_state(before, _state(sess, engine))

    playing_probe = _bc_probe(tmp_path / "refuse-playing", name="bundle")
    cfg = SessionConfig(**playing_probe.session_config_overrides())
    engine2 = ServerBcEngine()
    psess = DuplexSession(engine2, system_text="固定", history=[], cfg=cfg, seed=1, probe=playing_probe)
    psess.start(playing=True)
    before2 = _state(psess, engine2)
    with pytest.raises(RuntimeError, match="Audio span must be open"):
        psess.generate_live_backchannel()
    _assert_same_state(before2, _state(psess, engine2))


def test_recent_phrases_steer_decoding_and_reject_near_repeat_without_kv_change(tmp_path: Path) -> None:
    sess, engine = _opt_c_session(tmp_path, "anti-repeat")
    sess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True)
    before = _state(sess, engine)
    for _ in range(2):  # determinism: the same call twice gives the same outcome
        engine.generation.clear()
        engine.say("へえ。")
        res = sess.generate_live_backchannel(recent_phrases=("へえ",))
        assert res.raw_text == "へえ。"
        assert res.text == ""  # nucleus equals the recent phrase: rejected
        _assert_same_state(before, _state(sess, engine))


class FaultyBcEngine(ServerBcEngine):
    """Injects a decode failure after `fault_in` more decode calls, and records set_embeddings calls."""

    def __init__(self) -> None:
        super().__init__()
        self.fault_in: int | None = None
        self.embedding_calls: list[bool] = []

    def set_embeddings(self, enabled: bool) -> None:
        self.embedding_calls.append(bool(enabled))

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        if self.fault_in is not None:
            if self.fault_in == 0:
                self.fault_in = None
                raise RuntimeError("injected decode failure")
            self.fault_in -= 1
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)


@pytest.mark.parametrize("fault_after", [0, 1, 2])
def test_generate_failure_mid_generation_still_rolls_back_and_reenables_embeddings(tmp_path: Path, fault_after: int) -> None:
    engine = FaultyBcEngine()
    sess, engine = _opt_c_session(tmp_path, f"fault-{fault_after}", engine=engine)
    twin, twin_engine = _opt_c_session(tmp_path, f"fault-twin-{fault_after}")
    for _ in range(2):
        sess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True)
        twin.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True)
    before = _state(sess, engine)

    engine.generation.clear()
    engine.say("パネルの搬入だね。")
    engine.embedding_calls.clear()
    engine.fault_in = fault_after
    with pytest.raises(RuntimeError, match="injected decode failure"):
        sess.generate_live_backchannel()

    _assert_same_state(before, _state(sess, engine))
    assert engine.embedding_calls == [False, True], "embeddings must be re-enabled in finally"

    for i, chunk in enumerate(SCRIPT_TICKS[2:6]):
        assert _decision_row(sess.step_audio(chunk, auto=True)) == _decision_row(twin.step_audio(chunk, auto=True)), i
        _assert_same_state(_state(sess, engine), _state(twin, twin_engine))


# ---------------------------------------------------------------------------
# 3. ProactiveController max_consecutive_initiatives
# ---------------------------------------------------------------------------


def _ctrl(max_consecutive: int, cooldown: int = 3, silence: int = 2) -> ProactiveController:
    return ProactiveController(
        ProactiveConfig(
            continuation_enabled=False,
            initiative_enabled=True,
            initiative_silence_ticks=silence,
            initiative_cooldown_ticks=cooldown,
            max_consecutive_initiatives=max_consecutive,
        )
    )


def _start_pending(c: ProactiveController) -> None:
    c.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)


def _silent_tick(c: ProactiveController) -> str | None:
    return c.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=False, has_history=True)


def _fire_one(c: ProactiveController, max_ticks: int = 50) -> bool:
    """Drive silence until the controller fires an initiative, then confirm the reply has started."""
    for _ in range(max_ticks):
        if _silent_tick(c) == "initiative":
            c.on_proactive_fired("initiative")
            c.on_reply_started(proactive_kind="initiative")
            return True
    return False


def test_proactive_config_default_is_unlimited_and_cli_default_is_one() -> None:
    assert ProactiveConfig().max_consecutive_initiatives == 0
    args = parse_args(["--model", "m.gguf", "--mmproj", "p.gguf"])
    assert args.max_consecutive_initiatives == 1
    assert build_proactive_config(args).max_consecutive_initiatives == 1


def test_cap_zero_is_unlimited_across_cooldowns() -> None:
    c = _ctrl(0)
    for _ in range(5):
        _start_pending(c)
        assert _fire_one(c), "unlimited cap must allow repeated initiatives after cooldown"
    assert c.consecutive_initiatives == 5


def test_cap_one_blocks_second_initiative_even_after_cooldown_expires() -> None:
    c = _ctrl(1, cooldown=3, silence=2)
    _start_pending(c)
    assert _fire_one(c)
    assert c.consecutive_initiatives == 1
    _start_pending(c)
    fired_later = [_silent_tick(c) for _ in range(200)]
    assert all(out is None for out in fired_later)
    assert c.initiative_cooldown == 0  # the cooldown is long over: only the cap blocks it
    assert c.consecutive_initiatives == 1


def test_cap_two_allows_two_then_blocks_third() -> None:
    c = _ctrl(2)
    results = []
    for _ in range(3):
        _start_pending(c)
        results.append(_fire_one(c, max_ticks=200))
    assert results == [True, True, False]


def test_speech_resets_consecutive_count_and_reopens_cap() -> None:
    c = _ctrl(1)
    _start_pending(c)
    assert _fire_one(c)
    assert c.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=True, has_history=True) is None
    assert c.consecutive_initiatives == 0
    _start_pending(c)
    assert _fire_one(c)


@pytest.mark.parametrize("kind", [None, "continuation"])
def test_non_initiative_reply_start_resets_consecutive_count(kind: str | None) -> None:
    c = _ctrl(1)
    _start_pending(c)
    assert _fire_one(c)
    c.on_reply_started(proactive_kind=kind)
    assert c.consecutive_initiatives == 0
    _start_pending(c)
    assert _fire_one(c)


def test_initiative_reply_start_does_not_reset_consecutive_count() -> None:
    c = _ctrl(1)
    _start_pending(c)
    assert _fire_one(c)
    c.on_reply_started(proactive_kind="initiative")
    assert c.consecutive_initiatives == 1


def test_reset_clears_all_proactive_state() -> None:
    c = _ctrl(1)
    _start_pending(c)
    assert _fire_one(c)
    _start_pending(c)
    c.reset()
    assert (c.consecutive_initiatives, c.initiative_cooldown, c.initiative_pending, c.silent_ticks) == (0, 0, False, 0)
    _start_pending(c)
    assert _fire_one(c)


def test_exhaustive_event_sequences_never_exceed_cap() -> None:
    """Every event sequence up to length 6 over the controller's public events keeps the cap invariant."""
    events = ("pending", "tick", "speech", "reply_none", "reset")
    for cap in (1, 2):
        for seq in itertools.product(events, repeat=6):
            c = _ctrl(cap, cooldown=2, silence=2)
            for ev in seq:
                before = c.consecutive_initiatives
                if ev == "pending":
                    _start_pending(c)
                elif ev == "tick":
                    out = _silent_tick(c)
                    if out == "initiative":
                        assert before < cap, (cap, seq)
                        c.on_proactive_fired("initiative")
                        c.on_reply_started(proactive_kind="initiative")
                elif ev == "speech":
                    assert c.observe_tick(playing=False, decision=ACT_IDLE, speech_seen=True, has_history=True) is None
                    assert c.consecutive_initiatives == 0
                elif ev == "reply_none":
                    c.on_reply_started(proactive_kind=None)
                    assert c.consecutive_initiatives == 0
                else:
                    c.reset()
                assert c.consecutive_initiatives <= cap, (cap, seq)


# ---------------------------------------------------------------------------
# 4. WebSocket /v1/duplex + ListeningGuard + v0.9.2 server integration
# ---------------------------------------------------------------------------


@pytest.fixture
def bc_spy(monkeypatch: pytest.MonkeyPatch):
    original = DuplexSession.generate_live_backchannel
    calls: list[dict] = []
    failures = {"left": 0}

    def spy(self, **kwargs):
        calls.append({"recent": tuple(kwargs.get("recent_phrases", ())), "playing": self.playing})
        if failures["left"] > 0:
            failures["left"] -= 1
            raise RuntimeError("injected backchannel failure")
        return original(self, **kwargs)

    monkeypatch.setattr(DuplexSession, "generate_live_backchannel", spy)
    return SimpleNamespace(calls=calls, failures=failures)


def _app(tmp_path: Path, *, name: str, mode: str = "dynamic", wav_dir: Path | None = None, guard: GuardConfig | None = None):
    engine = ServerBcEngine()
    probe = _bc_probe(tmp_path / name)
    cfg = SessionConfig(**probe.session_config_overrides())
    cfg.temperature = 0.0
    app = create_app(
        engine,
        session_cfg=cfg,
        probe=probe,
        guard_cfg=guard or GuardConfig(silence_ticks=0, max_listen_seconds=0.0),
        stream_reply=True,
        tts_url=None,
        backchannel_mode=mode,
        backchannel_wav_dir=wav_dir,
    )
    return app, TestClient(app), engine


def _tick_next(ws, chunk: bytes) -> tuple[dict, dict | None]:
    """Send one tick; return its decision and the message right after it when the decision flagged a backchannel."""
    ws.send_bytes(chunk)
    while True:
        msg = ws.receive_json()
        if msg["type"] == "decision":
            break
    nxt = ws.receive_json() if msg["backchannel"] else None
    return msg, nxt


def _say_fresh(engine: ServerBcEngine, text: str | None) -> None:
    engine.generation.clear()
    if text:
        engine.say(text)


def test_dynamic_backchannel_emits_context_phrase_without_audio_and_feeds_recent(tmp_path: Path, bc_spy) -> None:
    app, client, engine = _app(tmp_path, name="dyn")
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        _say_fresh(engine, "パネルの搬入だね。")
        dec, bc = _tick_next(ws, _listen_chunk())
        assert dec["backchannel"] is True
        assert bc["type"] == "backchannel"
        assert bc["text"] == "パネルの搬入だね。"
        assert bc["dynamic"] is True
        assert "audio_url" not in bc
        assert isinstance(bc["latency_ms"], (int, float))
        assert bc_spy.calls[-1]["recent"] == ()

        second = None
        for _ in range(12):
            _say_fresh(engine, "そっか、搬入ですね。")
            dec, nxt = _tick_next(ws, _listen_chunk())
            if nxt is not None:
                second = nxt
                break
        assert second is not None and second["text"] == "そっか、搬入ですね。"
        assert bc_spy.calls[-1]["recent"] == ("パネルの搬入だね。",)

        _say_fresh(engine, "了解です。")
        ws.send_bytes(_speak_chunk())
        reply_seen: list[dict] = []
        _until(ws, "reply.done", reply_seen)
        types = [m["type"] for m in reply_seen]
        assert "reply.start" in types
        assert "backchannel" not in types
        assert app.state.runtime.session.playing is True


@pytest.mark.parametrize("scripted", ["何ですか？", "[skip]", ""], ids=["question", "skip", "empty"])
def test_dynamic_rejected_or_empty_generation_skips_without_static_fallback(tmp_path: Path, bc_spy, scripted: str) -> None:
    app, client, engine = _app(tmp_path, name="skip-no-fallback")
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        _say_fresh(engine, scripted or None)
        ws.send_bytes(_listen_chunk())
        seen: list[dict] = []
        dec = _until(ws, "decision", seen)
        assert dec["backchannel"] is True
        # No pre-canned static fallback may follow; next tick's decision arrives directly.
        _assert_no_backchannel_before(ws, _listen_chunk(), seen)
        assert bc_spy.calls[-1]["recent"] == (), "rejected text must not be recorded as recent"


def test_static_mode_never_generates_and_serves_wav(tmp_path: Path, bc_spy) -> None:
    wav_dir = tmp_path / "bc-wavs"
    wav_dir.mkdir()
    (wav_dir / "nod.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(32))
    app, client, engine = _app(tmp_path, name="static", mode="static", wav_dir=wav_dir)
    with client, client.websocket_connect("/v1/duplex") as ws:
        assert client.get("/health").json()["backchannel_mode"] == "static"
        _start(ws)
        _say_fresh(engine, "パネルの搬入だね。")  # must be ignored in static mode
        dec, bc = _tick_next(ws, _listen_chunk())
        assert bc["text"] == "うん"
        assert bc["dynamic"] is False
        assert bc["audio_url"] == "/v1/backchannel/nod.wav"
        assert "latency_ms" not in bc
    assert bc_spy.calls == []


def test_backchannel_generation_failure_recovers_clears_recent_and_stays_usable(tmp_path: Path, bc_spy) -> None:
    app, client, engine = _app(tmp_path, name="recover")
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        _say_fresh(engine, "パネルの搬入だね。")
        dec, bc = _tick_next(ws, _listen_chunk())
        assert bc["text"] == "パネルの搬入だね。"

        bc_spy.failures["left"] = 1
        recovered = None
        for _ in range(12):
            _say_fresh(engine, "そっか、搬入ですね。")
            dec, nxt = _tick_next(ws, _listen_chunk())
            if nxt is not None:
                recovered = nxt
                break
        assert recovered == {"type": "session.recovered", "during": "backchannel"}

        after = None
        for _ in range(12):
            _say_fresh(engine, "ほんとですね。")
            dec, nxt = _tick_next(ws, _listen_chunk())
            if nxt is not None and nxt["type"] == "backchannel":
                after = nxt
                break
        assert after is not None and after["text"] == "ほんとですね。"
        assert bc_spy.calls[-1]["recent"] == (), "recovery must clear recent backchannels"

        _say_fresh(engine, "大丈夫です。")
        ws.send_bytes(_speak_chunk())
        reply_seen: list[dict] = []
        _until(ws, "reply.done", reply_seen)
        assert "reply.start" in [m["type"] for m in reply_seen]
    with client:
        assert client.get("/health").json()["guard_counts"].get("recovery") == 1


def test_dynamic_generation_never_runs_while_playing_speaking_held_muted_or_dropped(tmp_path: Path, bc_spy) -> None:
    # PLAYING: the yield path and playing listen ticks must never generate.
    app, client, _engine = _app(tmp_path, name="gate-playing")
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        ws.send_json({"type": "playback.started", "playback_id": "p1", "text": "テスト", "userText": "ユーザー"})
        _until(ws, "playback.accepted")
        ws.send_bytes(_listen_chunk())
        seen: list[dict] = []
        _until(ws, "decision", seen)
        _assert_no_backchannel_before(ws, _listen_chunk(), seen)
        ws.send_bytes(_speak_chunk())
        yield_seen: list[dict] = []
        _until(ws, "yield", yield_seen)
        assert not [m for m in yield_seen if m["type"] == "backchannel"]
    assert bc_spy.calls == []

    # ACT_SPEAK: a reply tick must not generate a backchannel either.
    app, client, engine = _app(tmp_path, name="gate-speak")
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        _say_fresh(engine, "こんにちは。")
        ws.send_bytes(_speak_chunk())
        seen = []
        _until(ws, "reply.done", seen)
        assert "backchannel" not in [m["type"] for m in seen]
    assert bc_spy.calls == []

    # speak_held: the held tick is LISTEN with speak_held, and the 7-gate must block generation.
    guard = GuardConfig(silence_ticks=0, max_listen_seconds=0.0, hold_speak_on_voice=True)
    app, client, engine = _app(tmp_path, name="gate-held", guard=guard)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        ws.send_bytes(_speak_chunk())
        first_seen: list[dict] = []
        held = _until(ws, "decision", first_seen)
        assert held["name"] == "ACT_LISTEN"
        _assert_no_backchannel_before(ws, _silent_chunk(), first_seen)
    assert bc_spy.calls == []

    # muted and dropped_idle: silence before any speech.
    app, client, engine = _app(tmp_path, name="gate-muted")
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
        _assert_no_backchannel_before(ws, _silent_chunk(), muted_seen)
    assert bc_spy.calls == []


def test_health_exposes_v092_fields_and_rejects_bad_mode(tmp_path: Path) -> None:
    app, client, _engine = _app(tmp_path, name="health")
    with client:
        health = client.get("/health").json()
    assert health["version"] == "0.9.2"
    assert health["backchannel_mode"] == "dynamic"
    assert health["probe_bundle"] == "bc-bundle"
    assert health["backchannel_enabled"] is True
    with pytest.raises(ValueError, match="backchannel_mode"):
        _app(tmp_path, name="bad-mode", mode="bogus")


def test_cli_flags_parse_and_wire_into_configs() -> None:
    base = ["--model", "m.gguf", "--mmproj", "p.gguf"]
    default = parse_args(base)
    assert default.backchannel_mode == "dynamic"
    assert default.backchannel_max_tokens == 24
    assert default.max_consecutive_initiatives == 1

    custom = parse_args(
        base + ["--backchannel-mode", "static", "--backchannel-max-tokens", "8", "--max-consecutive-initiatives", "0"]
    )
    assert custom.backchannel_mode == "static"
    assert custom.backchannel_max_tokens == 8
    assert build_proactive_config(custom).max_consecutive_initiatives == 0


def test_main_passes_backchannel_flags_to_create_app() -> None:
    tree = ast.parse((SRC / "server.py").read_text(encoding="utf-8"))
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [n for n in ast.walk(main_fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "create_app"]
    assert calls, "main must call create_app"
    keywords = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
    assert keywords.get("backchannel_mode") == "args.backchannel_mode"
    assert keywords.get("backchannel_max_tokens") == "args.backchannel_max_tokens"


def test_v092_bundle_loads_and_shares_weights_with_parent() -> None:
    probe = OptionCProbe(V092_BUNDLE)
    assert probe.has_backchannel is True
    cfg = json.loads((V092_BUNDLE / "probe_config.json").read_text(encoding="utf-8"))
    parent = json.loads((PARENT_BUNDLE / "probe_config.json").read_text(encoding="utf-8"))
    assert cfg["model_version"] == "v0.9.2"
    assert cfg["parent_bundle"] == PARENT_BUNDLE.name
    assert cfg["backchannel_calibration"] == {
        "threshold": 0.9,
        "release_threshold": 0.4,
        "ema_alpha": 1.0,
        "min_speech_ticks": 1,
        "cooldown_ticks": 1,
        "confirm_ticks": 1,
    }
    assert cfg["heads"]["backchannel"] == parent["heads"]["backchannel"]
    digest = hashlib.sha256((V092_BUNDLE / "probe_weights.npz").read_bytes()).hexdigest()
    assert digest == PARENT_WEIGHTS_SHA256
    assert hashlib.sha256((PARENT_BUNDLE / "probe_weights.npz").read_bytes()).hexdigest() == PARENT_WEIGHTS_SHA256


def test_backchannel_rising_edge_release_threshold_prevents_same_pause_double_fire(tmp_path: Path) -> None:
    """With release_threshold set and cooldown/min_speech=1, consecutive high ticks fire once until prob drops."""
    bundle = write_bundle(
        tmp_path / "edge-bundle",
        [constant_bc_member()],
        backchannel_calibration={
            "threshold": 0.9,
            "release_threshold": 0.4,
            "ema_alpha": 1.0,
            "min_speech_ticks": 1,
            "cooldown_ticks": 1,
            "confirm_ticks": 1,
        },
    )
    probe = OptionCProbe(bundle)
    engine = ServerBcEngine()
    sess = DuplexSession(engine, system_text="固定", history=[], cfg=SessionConfig(**probe.session_config_overrides()), seed=1, probe=probe)
    sess.start(playing=False)

    # Constant high probability fires only on the first tick, then stays disarmed without any multi-tick cooldown timer.
    fires = [sess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True).backchannel for _ in range(5)]
    assert fires == [True, False, False, False, False]


# ---------------------------------------------------------------------------
# 5. Full-layer AST firewall and HTML/JS sanity
# ---------------------------------------------------------------------------

LATCH_ATTRS = {"playing", "speech_seen_in_span"}
ENGINE_FSM_ATTRS = {"in_audio_span", "audio_span_tokens", "cur_pos"}


def _is_session_like(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in ("session", "psess")
    return isinstance(node, ast.Attribute) and node.attr == "session"


def _is_engine_like(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "engine"
    return isinstance(node, ast.Attribute) and node.attr == "engine"


def _firewall_violations(source: str, label: str) -> list[str]:
    tree = ast.parse(source, filename=label)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if _is_session_like(node.value) and node.attr.startswith("_"):
                out.append(f"{label}:{node.lineno}: private session access .{node.attr}")
            if _is_session_like(node.value) and isinstance(node.ctx, ast.Store) and node.attr in LATCH_ATTRS:
                out.append(f"{label}:{node.lineno}: direct FSM latch write .{node.attr}")
            if _is_engine_like(node.value) and isinstance(node.ctx, ast.Store) and node.attr in ENGINE_FSM_ATTRS:
                out.append(f"{label}:{node.lineno}: direct engine FSM write .{node.attr}")
            if _is_session_like(node.value) and node.attr == "__dict__":
                out.append(f"{label}:{node.lineno}: session __dict__ access")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
            "getattr",
            "setattr",
            "delattr",
            "vars",
        ):
            if node.args and _is_session_like(node.args[0]):
                out.append(f"{label}:{node.lineno}: {node.func.id}() on session")
            for arg in node.args[1:2]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value
                    if name.startswith("_") or name in LATCH_ATTRS | ENGINE_FSM_ATTRS:
                        if node.args and (_is_session_like(node.args[0]) or _is_engine_like(node.args[0])):
                            out.append(f"{label}:{node.lineno}: {node.func.id}() with private/latch name {name!r}")
    return out


def test_server_and_proactive_have_zero_firewall_violations() -> None:
    violations: list[str] = []
    for name in ("server.py", "proactive.py"):
        path = SRC / name
        violations += _firewall_violations(path.read_text(encoding="utf-8"), str(path))
    assert violations == []


def test_firewall_checker_catches_seeded_violations() -> None:
    # Negative control: the checker must flag each bypass shape, or the test above proves nothing.
    seeded = {
        "private write": "session._turn_start = 0\n",
        "latch write": "runtime.session.playing = True\n",
        "latch via session name": "session.speech_seen_in_span = False\n",
        "private call": "session._open_span(1)\n",
        "getattr bypass": "getattr(session, '_kv_tokens')\n",
        "setattr latch": "setattr(session, 'playing', True)\n",
        "engine fsm write": "engine.in_audio_span = True\n",
    }
    for label, src in seeded.items():
        assert _firewall_violations(src, label), f"checker missed: {label}"
    assert _firewall_violations("session.step_audio(chunk)\nx = session.playing\n", "clean") == []


def _script_blocks(html: str) -> list[str]:
    return re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S | re.I)


def test_talk_ui_javascript_parses_and_backchannel_paths_are_wired(tmp_path: Path) -> None:
    html = (SRC / "talk_ui.html").read_text(encoding="utf-8")
    scripts = _script_blocks(html)
    assert scripts, "talk_ui.html has no <script> block"
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; JS syntax check not run")
    for i, body in enumerate(scripts):
        target = tmp_path / f"talk_script_{i}.js"
        target.write_text(body, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(target)], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr

    joined = "\n".join(scripts)
    assert "function playBackchannelTts(" in joined
    stop = re.search(r"function stopBackchannel\(\)\s*\{(.*?)\n\}", joined, flags=re.S)
    assert stop is not None, "stopBackchannel not found"
    assert "bcAbort.abort()" in stop.group(1)
    assert "bcSource.stop()" in stop.group(1)
    assert re.search(r"msg\.dynamic\s*&&\s*msg\.text\)\s*playBackchannelTts\(msg\.text\)", joined)
    assert re.search(r'case "reply\.start":\s*stopBackchannel\(\);', joined)
