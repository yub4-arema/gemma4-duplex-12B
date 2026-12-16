"""History keeps past user audio, dodging replies are quarantined, and a long call stays inside `n_ctx`.

Why these exist: with the ASR text standing in for past audio and a prompt full of signal wording, 14
turns in a row answered "えっ、何ですか" / noise / English (`work/diag_grounding_v2/report.md`). The fix
is three guards, each pinned here: audio stays in history, a dodging turn never enters history or KV,
and the KV (which now holds audio of every past turn) is trimmed before it overflows.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import StrictKVEngine, pcm_tick  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_LISTEN,
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    STEP_FRAMES,
    TURN_END,
    HistoryTurn,
)
from tofu_duplex.server import DEFAULT_TALK_PROMPT, STEP_SAMPLES, build_session_config, create_app, parse_args  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig, is_escape_reply  # noqa: E402

FRAMES_PER_STEP = STEP_SAMPLES // AUDIO_FRAME_SAMPLES


# --------------------------------------------------------------------------- the detector
ESCAPES = [
    "えっ、何ですか？",
    "えっ、何ですか。もう一度お願いします。",
    "あれ、なにを言ってるんですか？",
    "ノイズだけで聞き取れませんでした。",
    "なんだか奇妙な音が聞こえますね。",
    "通信状態が悪いみたいですね。",
    "言語スイッチが入ったんでしょうか。",
    "音声ファイルですか？",
    "英語のように聞こえました。",
    "英語っぽいノイズですね。",
    "雑音ばかりで、音声が途切れています。",
]
CONVERSATION = [
    "英語の課題、締め切り前にやばいです。",
    "ノイズキャンセリング、いいですよね。トウフも欲しいです。",
    "えっ、何それ！ 面白そうです。",
    "えっ、本当ですか！ 知ってます、って言いたいところですが初耳です。",
    "お昼は学食のカレーですか。羨ましいです。",
    "音声認識の講義、実は一番好きなんです。",
    "ご学友、それはつらいですね。今日はもう休んでください。",
    "通話アプリの話ですか？ 新しいのを使ってるんですね。",
    "",
]


@pytest.mark.parametrize("text", ESCAPES)
def test_dodging_replies_are_recognised(text: str) -> None:
    assert is_escape_reply(text)


@pytest.mark.parametrize("text", CONVERSATION)
def test_answers_are_never_taken_for_dodges(text: str) -> None:
    assert not is_escape_reply(text)


# --------------------------------------------------------------------------- the prompt
def test_default_prompt_is_short_and_free_of_signal_wording() -> None:
    assert 250 <= len(DEFAULT_TALK_PROMPT) <= 350
    for word in ("AI", "演算", "思考回路", "バグ", "受信", "通信", "通話"):
        assert word not in DEFAULT_TALK_PROMPT, word
    assert "調咲トウフ" in DEFAULT_TALK_PROMPT and "ご学友" in DEFAULT_TALK_PROMPT


def test_cli_defaults_keep_audio_and_quarantine_on() -> None:
    args = parse_args(["--model", "m", "--mmproj", "p"])
    assert args.replace_history_with_asr is False
    assert build_session_config(args).quarantine_escape_replies is True
    off = parse_args(["--model", "m", "--mmproj", "p", "--replace-history-with-asr", "--no-quarantine-escape"])
    assert off.replace_history_with_asr is True
    assert build_session_config(off).quarantine_escape_replies is False


# --------------------------------------------------------------------------- over the websocket
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


class _Engine(StrictKVEngine):
    def say(self, text: str) -> None:
        self.generation.extend([self.tokenize(c)[0] for c in text] + [TURN_END])

    def kv_text(self) -> str:
        return "".join(self.token_to_piece(int(v)) for kind, v in self.slots if kind == "tok")


def _bytes(counter: int) -> bytes:
    return (pcm_tick(counter, FRAMES_PER_STEP) * 32767.0).astype("<i2").tobytes()


def _until(ws, kind: str, seen: list[dict] | None = None) -> dict:
    for _ in range(100):
        msg = ws.receive_json()
        if seen is not None:
            seen.append(msg)
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"never received {kind}")


def _turn(ws, engine: _Engine, counter: int, reply: str) -> list[dict]:
    engine.say(reply)
    engine.decisions.append(ACT_SPEAK)
    ws.send_bytes(_bytes(counter))
    seen: list[dict] = []
    _until(ws, "reply.done", seen)
    return seen


def _stop(ws, text: str) -> None:
    ws.send_json({"type": "playback.stopped", "spokenPrefix": text})
    _until(ws, "listening.resumed")


def _consistent(app, engine: _Engine) -> None:
    assert engine.violations == [] and engine.literal_pad_decodes == 0
    assert app.state.runtime.session.trace_tokens() == engine.expected_trace()


def test_transcript_is_shown_but_the_model_keeps_hearing_the_audio() -> None:
    engine = _Engine()
    app = create_app(engine, asr_fn=lambda _pcm: "きょうは雨ですね", session_cfg=SessionConfig(temperature=0.0))
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        seen = _turn(ws, engine, 1, "そうですね。")
        if not any(m["type"] == "transcript.ready" for m in seen):
            _until(ws, "transcript.ready", seen)
        ready = next(m for m in seen if m["type"] == "transcript.ready")
        assert ready["text"] == "きょうは雨ですね" and ready["replaced"] is False

        session = app.state.runtime.session
        assert [t.user_text for t in session.history] == [None]
        assert session.text_history()[0].user_text == "きょうは雨ですね"
        _stop(ws, "そうですね。")
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_bytes(2))
        _until(ws, "decision")
        assert len(engine.audio_blocks()) == 2 and len(engine.audio_blocks()[0]) == FRAMES_PER_STEP
        assert "きょうは雨" not in engine.kv_text()
        _consistent(app, engine)


def test_opt_in_replaces_the_audio_with_its_transcript() -> None:
    engine = _Engine()
    app = create_app(
        engine,
        asr_fn=lambda _pcm: "きょうは雨ですね",
        session_cfg=SessionConfig(temperature=0.0),
        replace_history_with_asr=True,
    )
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        seen = _turn(ws, engine, 1, "そうですね。")
        if not any(m["type"] == "transcript.ready" for m in seen):
            _until(ws, "transcript.ready", seen)
        assert next(m for m in seen if m["type"] == "transcript.ready")["replaced"] is True
        assert [t.user_text for t in app.state.runtime.session.history] == ["きょうは雨ですね"]


def test_recovery_rebuilds_the_conversation_from_remembered_transcripts() -> None:
    engine = _Engine()
    app = create_app(engine, asr_fn=lambda _pcm: "きょうは雨ですね", session_cfg=SessionConfig(temperature=0.0))
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        seen = _turn(ws, engine, 1, "そうですね。")
        if not any(m["type"] == "transcript.ready" for m in seen):
            _until(ws, "transcript.ready", seen)
        runtime = app.state.runtime
        with runtime.kv_lock:
            runtime.recover("test")
        assert [(t.user_text, t.ai_text) for t in runtime.session.history] == [("きょうは雨ですね", "そうですね。")]


def test_a_dodging_reply_never_enters_history_or_kv() -> None:
    engine = _Engine()
    app = create_app(engine, asr_fn=lambda _pcm: "ダジャレ", session_cfg=SessionConfig(temperature=0.0))
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        _turn(ws, engine, 1, "こんにちは。")
        _stop(ws, "こんにちは。")
        session = app.state.runtime.session
        assert len(session.history) == 1

        seen = _turn(ws, engine, 2, "えっ、何ですか？")
        if not any(m["type"] == "transcript.ready" for m in seen):
            _until(ws, "transcript.ready", seen)
        ready = next(m for m in seen if m["type"] == "transcript.ready")
        assert ready["text"] == "ダジャレ"  # the screen still shows what the user said
        assert [m["text"] for m in seen if m["type"] == "clause"] == ["えっ、何ですか？"]  # and what was said back
        assert len(session.history) == 1 and session.quarantined_turns == 1
        assert "何ですか" not in engine.kv_text()
        assert len(engine.audio_blocks()) == 2  # turn 1, and the open playback span
        _consistent(app, engine)

        _stop(ws, "えっ")  # what was heard of the dodge must not rewrite the turn before it
        assert [t.ai_text for t in session.history] == ["こんにちは。"]
        assert "えっ" not in engine.kv_text()
        _consistent(app, engine)

        _turn(ws, engine, 3, "いいですね。")
        _stop(ws, "いいですね。")
        assert [t.ai_text for t in session.history] == ["こんにちは。", "いいですね。"]
        assert client.get("/health").json()["quarantined_turns"] == 1
        _consistent(app, engine)


def test_quarantine_can_be_switched_off() -> None:
    engine = _Engine()
    app = create_app(engine, session_cfg=SessionConfig(temperature=0.0, quarantine_escape_replies=False))
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        _turn(ws, engine, 1, "えっ、何ですか？")
        assert [t.ai_text for t in app.state.runtime.session.history] == ["えっ、何ですか？"]
        _consistent(app, engine)


def test_barge_in_on_a_quarantined_reply_keeps_the_conversation_consistent() -> None:
    engine = _Engine()
    app = create_app(engine, session_cfg=SessionConfig(temperature=0.0))
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        _turn(ws, engine, 1, "こんにちは。")
        _stop(ws, "こんにちは。")
        _turn(ws, engine, 2, "ノイズだけで聞き取れませんでした。")
        ws.send_json({"type": "playback.stopped", "spokenPrefix": "ノイズ", "triggeredByYield": True})
        _until(ws, "listening.resumed")
        session = app.state.runtime.session
        assert [t.ai_text for t in session.history] == ["こんにちは。"]
        _turn(ws, engine, 3, "なるほど。")
        _stop(ws, "なるほど。")
        assert [t.ai_text for t in session.history] == ["こんにちは。", "なるほど。"]
        _consistent(app, engine)


# --------------------------------------------------------------------------- a long call
class _CtxEngine(StrictKVEngine):
    """Fails like llama.cpp does once the context is full, and counts rebuilds of the whole history."""

    def __init__(self, n_ctx: int = 8192) -> None:
        super().__init__(n_ctx=n_ctx)
        self.peak = 0
        self.rebuilds = 0
        self.decoded_per_turn: list[int] = []
        self._decoded = 0

    def _append(self, kind: str, value: object) -> None:
        if self.cur_pos >= self.cfg.n_ctx:
            raise RuntimeError(f"context full at {self.cur_pos}")
        super()._append(kind, value)
        self.peak = max(self.peak, self.cur_pos)
        self._decoded += 1

    def rollback(self, pos: int) -> None:
        # Why 40: a system prefix is ~15 tokens here, and a trim is the only thing that rolls back that far.
        if pos < 40 < self.cur_pos:
            self.rebuilds += 1
        super().rollback(pos)

    def say(self, text: str) -> None:
        self.generation.extend([self.tokenize(c)[0] for c in text] + [TURN_END])

    def end_turn(self) -> None:
        self.decoded_per_turn.append(self._decoded)
        self._decoded = 0


def _drive_call(turns: int, ticks_per_turn: int, cfg: SessionConfig | None = None):
    engine = _CtxEngine()
    session = DuplexSession(engine, system_text="固定", cfg=cfg or SessionConfig(temperature=0.0))
    session.start()
    counter = 0
    for t in range(turns):
        for _ in range(ticks_per_turn - 1):
            counter += 1
            engine.decisions.append(ACT_LISTEN)
            session.step_audio(pcm_tick(counter, STEP_FRAMES))
        counter += 1
        engine.decisions.append(ACT_SPEAK)
        res = session.step_audio(pcm_tick(counter, STEP_FRAMES))
        assert res is not None and res.decision == ACT_SPEAK
        engine.say(f"{t}ばんめの返事です。そうなんですね。")
        gen = session.generate_reply()
        session.enter_playing(None, res.audio_tokens_in_turn, gen.text)
        session.transition_playing_to_listening(gen.text, triggered_by_yield=False)
        engine.end_turn()
        assert engine.violations == [] and engine.literal_pad_decodes == 0, t
        assert session.trace_tokens() == engine.expected_trace(), t
    return engine, session


def test_forty_turns_of_audio_history_stay_inside_the_context() -> None:
    # 20 ticks of 240 ms x 6 frames = 120 audio tokens a turn: about 5 s of speech per turn.
    engine, session = _drive_call(turns=60, ticks_per_turn=20)
    assert engine.peak < engine.cfg.n_ctx
    assert engine.peak > SessionConfig().ctx_soft_limit  # the call really did fill the context
    assert 1 <= engine.rebuilds <= 60 // 5  # trimmed in steps, not once per turn
    assert len(session.history) >= 20  # and still remembers a good stretch of the call
    assert all(t.user_text is None for t in session.history)  # audio, not text, the whole way


def test_trimming_to_a_lower_mark_rebuilds_less_often_than_trimming_at_the_limit() -> None:
    stepwise, _ = _drive_call(60, 20, SessionConfig(temperature=0.0, ctx_trim_target=SessionConfig().ctx_soft_limit))
    lowered, _ = _drive_call(60, 20)
    assert lowered.rebuilds * 3 <= stepwise.rebuilds
    assert max(lowered.decoded_per_turn) < max(stepwise.decoded_per_turn)


def test_longer_utterances_still_fit() -> None:
    # 45 s is the guard's cap on one span; 8 turns of 20 s each overflow a naive history.
    engine, session = _drive_call(turns=12, ticks_per_turn=80)
    assert engine.peak < engine.cfg.n_ctx
    assert len(session.history) >= 2


def test_text_history_is_trimmed_by_the_same_rule() -> None:
    engine = _CtxEngine()
    cfg = SessionConfig(temperature=0.0, ctx_soft_limit=600, ctx_trim_target=300)
    session = DuplexSession(engine, system_text="固定", cfg=cfg)
    session.history = [HistoryTurn(user_text="あ" * 40, ai_text="い" * 40) for _ in range(12)]
    session.start()
    assert engine.cur_pos > 600
    engine.decisions.append(ACT_SPEAK)
    res = session.step_audio(pcm_tick(1, STEP_FRAMES))
    assert res is not None
    engine.say("はい。")
    gen = session.generate_reply()
    session.enter_playing(None, res.audio_tokens_in_turn, gen.text)
    assert engine.cur_pos <= 600
    assert 2 < len(session.history) < 12
    assert engine.violations == [] and session.trace_tokens() == engine.expected_trace()
