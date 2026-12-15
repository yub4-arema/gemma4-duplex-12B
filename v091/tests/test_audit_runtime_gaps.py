"""Audit of runtime gaps the existing model checks do not reach (listening / playing / generation overlaps).

Every test here is deterministic (fixed seeds, strict KV fakes). A failing test marks a real defect and
names it in `v091/work/audit/report.md`; nothing here is skipped or expected to fail.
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

from fsm_harness import AUDIO, Harness, Params, StrictKVEngine, pcm_tick  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    TURN_END,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig, is_escape_reply  # noqa: E402

# --------------------------------------------------------------------------- escape detector, plain talk
PLAIN_ANSWERS = [
    "はい、音声はちゃんと聞こえてますよ。",  # the usual answer to "can you hear me?"
    "聞こえてますよ！ 音声も問題なしです。",
    "音声認識は、通信が安定しているほど精度が上がりますよ。",
    "通信の仕組みって面白いですよね。音声を小さなパケットに分けて送るんです。",
    "英語のノイズ除去の論文を読んだので、音声の話ならお任せください。",
]


@pytest.mark.parametrize("text", PLAIN_ANSWERS)
def test_ordinary_answers_that_mention_audio_words_are_not_dodges(text: str) -> None:
    assert not is_escape_reply(text), text


def test_a_quarantined_false_positive_would_erase_the_users_question_from_history() -> None:
    """What the wrong quarantine costs: the model never sees that "can you hear me?" was asked."""
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 6))
    engine.generation.extend([engine.tokenize(c)[0] for c in "はい、音声は聞こえてますよ。"] + [TURN_END])
    reply = session.generate_reply().text
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=6, ai_text=reply)
    assert [t.ai_text for t in session.history] == [reply]


# --------------------------------------------------------------------------- playback stop vs history
def _speak_via_session(engine: StrictKVEngine, session: DuplexSession, text: str, counter: int = 1) -> str:
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(counter, 6))
    engine.generation.extend([engine.tokenize(c)[0] for c in text] + [TURN_END])
    reply = session.generate_reply().text
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=6, ai_text=reply)
    return reply


def test_a_zero_audio_window_does_not_let_the_stop_rewrite_an_older_turn() -> None:
    """`max_audio_history_turns=0` drops the turn just committed; the stop then edits `history[-1]`, an older one."""
    engine = StrictKVEngine()
    older = HistoryTurn(user_text="前の質問", ai_text="前の答え")
    session = DuplexSession(
        engine, system_text="固定", history=[older], cfg=SessionConfig(temperature=0.0, max_audio_history_turns=0)
    )
    session.start()
    reply = _speak_via_session(engine, session, "今の答えです。")
    session.transition_playing_to_listening(spoken_prefix=reply, triggered_by_yield=False)
    assert [t.ai_text for t in session.history if t.user_text == "前の質問"] == ["前の答え"]


pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from test_server_runtime import FRAMES_PER_STEP, _app, _bytes, _assert_kv_consistent, _ServerEngine, _speak, _step, _until  # noqa: E402


def test_a_judge_history_override_during_playback_is_not_rewritten_by_the_stop() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _speak(ws, engine, 1, "こんにちは。")
        override = [{"user_text": "配信の質問", "ai_text": "配信の答え"}]
        assert client.post("/v1/judge", json={"user_text": "コメント", "history": override}).status_code == 200
        ws.send_json({"type": "playback.stopped", "playback_id": "u1", "spokenPrefix": "こん"})
        _until(ws, "listening.resumed")
        assert [(t.user_text, t.ai_text) for t in app.state.runtime.session.history] == [("配信の質問", "配信の答え")]
        _assert_kv_consistent(app, engine)


def test_a_reconnect_without_session_start_does_not_inherit_the_old_playback() -> None:
    """`runtime.session` outlives the socket: a client that skips `session.start` must still be answered."""
    engine = _ServerEngine()
    app, client = _app(engine)
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            _speak(ws, engine, 1, "こんにちは。")  # the client vanishes while the reply is "playing"
        with client.websocket_connect("/v1/duplex") as ws:
            assert app.state.runtime.session.playing is False, "the new connection starts inside the old playback"
            engine.say("はい。")
            engine.decisions.append(ACT_SPEAK)
            ws.send_bytes(_step(5))
            _until(ws, "reply.done")


def test_a_disconnect_in_the_middle_of_playback_leaves_no_half_open_span_for_the_next_client() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            engine.decisions.append(ACT_LISTEN)
            ws.send_bytes(_step(1))
            _until(ws, "decision")
        with client.websocket_connect("/v1/duplex") as ws:
            # A fresh client has said nothing yet: the previous caller's audio must not be in its span.
            assert engine.live_frames() == 0


# --------------------------------------------------------------------------- long random walk, small window and context
def _walk_invariants(h: Harness, history_audio: list[list[bytes]]) -> None:
    engine, session = h.engine, h.session
    assert engine.violations == []
    assert engine.literal_pad_decodes == 0, "AUDIO_PAD_ID decoded as literal text"
    assert engine.cur_pos == len(engine.slots) <= engine.cfg.n_ctx
    assert session.trace_tokens() == engine.expected_trace(), "session KV mirror diverged"
    blocks = engine.audio_blocks()
    assert engine.violations == []
    assert blocks and blocks[-1] == h.span, "live span differs from what was heard since it opened"
    kept = blocks[:-1]
    audio_turns = [t for t in session.history if t.user_text is None]
    assert len(kept) == len(audio_turns), f"{len(kept)} audio blocks for {len(audio_turns)} raw-audio turns"
    it = iter(history_audio)
    assert all(any(block == past for past in it) for block in kept), "KV holds audio that was never a turn, or reordered"
    assert all(t.user_audio_n_tokens is not None for t in audio_turns)


@pytest.mark.parametrize("seed", range(12))
def test_random_walk_with_a_tight_window_and_context_keeps_kv_and_history_consistent(seed: int) -> None:
    rng = np.random.default_rng(seed)
    h = Harness(Params(onset=int(rng.integers(1, 3)), fallback=3, max_span=int(rng.integers(3, 6)), frames_per_tick=2))
    h.session.cfg.max_audio_history_turns = [None, 1, 2, 3][seed % 4]
    h.session.cfg.ctx_soft_limit, h.session.cfg.ctx_trim_target = 90, 45
    h.session.start()
    history_audio: list[list[bytes]] = []
    last_turns = 0
    for _ in range(260):
        acts = h.actions()
        action = str(rng.choice(acts))
        if action == "asr":
            continue  # replaced audio is a separate path; the window and trim are under test here
        h.apply(action, check=False)
        if len(h.turns) > last_turns:
            history_audio.append(h.turns[-1].audio)
            last_turns = len(h.turns)
        _walk_invariants(h, history_audio)


class _FlakyEngine(_ServerEngine):
    """Fails the next decode once, as llama.cpp does when a batch does not fit."""

    fail_once = False

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        if self.fail_once and tokens:
            self.fail_once = False
            raise RuntimeError("decode failed")
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)


def test_a_failed_comment_turn_does_not_silently_discard_the_utterance_being_heard() -> None:
    engine = _FlakyEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        _until(ws, "decision")
        assert engine.live_frames() == FRAMES_PER_STEP
        engine.fail_once = True
        engine.say("はい。")
        assert client.post("/v1/judge", json={"user_text": "コメント"}).status_code == 200
        assert engine.live_frames() == FRAMES_PER_STEP, "the half-heard utterance vanished with no `session.recovered`"


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "session.start", "history": [{"evt_id": "x", "ai_text": "a", "user_text": "b"}]},
        {"type": "session.start", "history": [{"ai_text": "a", "user_text": None}]},
    ],
)
def test_a_malformed_session_start_is_refused_without_dropping_the_connection(bad: dict) -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        ws.send_json(bad)
        ws.send_json({"type": "session.start", "system_text": "固定"})
        assert _until(ws, "session.ready")["type"] == "session.ready"


def test_a_stream_comment_answer_about_audio_is_not_quarantined_as_a_dodge() -> None:
    """The dodge loop is an audio-grounding failure; a typed comment and its answer are not part of it."""
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    session.enter_playing(
        user_turn_text="通信の話を聞きたいです", user_audio_n_tokens=None, ai_text="音声は小さなパケットに分けて通信するんですよ。"
    )
    assert [t.user_text for t in session.history] == ["通信の話を聞きたいです"]


def test_what_was_heard_of_a_cut_off_dodge_is_not_written_back_into_history() -> None:
    """P0-3 cut-off path: `amend_interrupted_reply` bypasses the quarantine that `enter_playing` applies."""
    engine = StrictKVEngine()
    session = DuplexSession(engine, system_text="固定", cfg=SessionConfig(temperature=0.0))
    session.start()
    engine.decisions.append(ACT_SPEAK)
    session.step_audio(pcm_tick(1, 6))
    engine.generation.extend([engine.tokenize(c)[0] for c in "えっ、何ですか？もう一度お願いします。"] + [TURN_END])
    result = session.generate_reply()
    assert is_escape_reply(result.text)
    session.transition_playing_to_listening(spoken_prefix="", triggered_by_yield=True, interrupted_user_audio_n_tokens=6)
    session.amend_interrupted_reply("えっ、何ですか")
    assert all(not is_escape_reply(t.ai_text) for t in session.history), [t.ai_text for t in session.history]
    assert "何ですか" not in "".join(engine.token_to_piece(v) for k, v in engine.slots if k == "tok")


# --------------------------------------------------------------------------- talk_ui.html, run under node
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

TALK_UI = V09_ROOT / "src" / "tofu_duplex" / "talk_ui.html"


def _run_node(script: str) -> dict:
    node = shutil.which("node")
    assert node, "node is needed to run the page's own functions"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60, check=True)
    return json.loads(out.stdout)


def _ui_function(name: str) -> str:
    html = TALK_UI.read_text(encoding="utf-8")
    start = html.index(f"function {name}(")
    depth, i = 0, html.index("{", start)
    for j in range(i, len(html)):
        depth += html[j] == "{"
        depth -= html[j] == "}"
        if depth == 0:
            return html[start : j + 1]
    raise AssertionError(name)


def test_spoken_prefix_is_always_a_prefix_of_the_reply_and_never_goes_backwards() -> None:
    script = (
        _ui_function("spokenPrefix")
        + """
const ctx = { currentTime: 0 };
let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const alphabet = ["あ","い","う","、","。","！","\\n"," ","[motion:wave]","[calm, dry]"];
let bad = [];
for (let n = 0; n < 300; n++) {
  const pieces = Array.from({length: 1 + Math.floor(rnd()*8)}, () => Array.from({length: 1 + Math.floor(rnd()*7)}, () => alphabet[Math.floor(rnd()*alphabet.length)]).join(""));
  const text = pieces.join("");
  // clauses as the page builds them: the server's trimmed sentences, some merged into one spoken clause
  const clauses = []; let t = 1;
  for (const p of pieces) {
    const trimmed = p.trim(); if (!trimmed) continue;
    const parts = rnd() < 0.3 && clauses.length ? null : [trimmed];
    if (!parts) { clauses[clauses.length-1].parts.push(trimmed); continue; }
    const duration = 0.5 + rnd(); clauses.push({parts, start: t, duration}); t += duration;
  }
  const r = { text, clauses };
  let prev = 0;
  for (let now = 0; now <= t + 1; now += 0.1) {
    ctx.currentTime = now;
    const heard = spokenPrefix(r);
    if (!text.startsWith(heard) || heard.length < prev) { bad.push({text, now, heard}); break; }
    prev = heard.length;
  }
}
console.log(JSON.stringify({bad: bad.slice(0, 3), count: bad.length}));
"""
    )
    result = _run_node(script)
    assert result["count"] == 0, result["bad"]


# --------------------------------------------------------------------------- text helpers: properties
from tofu_duplex.server import SentenceCutter  # noqa: E402
from tofu_duplex.session import is_repeat_reply  # noqa: E402


@pytest.mark.parametrize("seed", range(10))
def test_sentence_cutter_loses_and_invents_nothing(seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    alphabet = list("あいうえおか") + ["、", "。", "！", "？", "!", "?", "\n", " ", "[motion:nod]", "[expr:smile]"]
    for _ in range(200):
        text = "".join(rng.choice(alphabet) for _ in range(int(rng.integers(0, 80))))
        cuts = sorted(int(c) for c in rng.integers(0, len(text) + 1, size=int(rng.integers(0, 9))))
        cutter = SentenceCutter()
        out: list[str] = []
        for a, b in zip([0, *cuts], [*cuts, len(text)]):
            out += cutter.push(text[a:b])
        out += cutter.flush()
        assert "".join("".join(out).split()) == "".join(text.split()), (text, out)
        assert all(s == s.strip() and s for s in out)


@pytest.mark.parametrize("seed", range(5))
def test_repeat_check_ignores_only_spacing_and_punctuation(seed: int) -> None:
    rng = np.random.default_rng(2000 + seed)
    words = list("今日はいい天気ですね散歩に行きましょう明日雨かも")
    for _ in range(100):
        base = "".join(rng.choice(words) for _ in range(int(rng.integers(5, 30))))
        noisy = "".join(c + str(rng.choice(["", " ", "、", "。", "！"])) for c in base)
        assert is_repeat_reply(noisy, ["別の話題です。", base])
        assert not is_repeat_reply(noisy, [base, "a", "b", "c"]), "only the last three replies count"


# --------------------------------------------------------------------------- WebSocket + judge random walk
@pytest.mark.parametrize("seed", range(8))
def test_random_wire_sequences_keep_kv_and_history_consistent(seed: int) -> None:
    rng = np.random.default_rng(seed)
    engine = _ServerEngine()
    cfg = SessionConfig(
        temperature=0.0, max_audio_history_turns=[None, 1, 3][seed % 3], ctx_soft_limit=120, ctx_trim_target=60
    )
    from tofu_duplex.server import create_app  # noqa: PLC0415

    app = create_app(engine, session_cfg=cfg, stream_reply=bool(seed % 2))
    counter = 0
    playback: str | None = None
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        session = app.state.runtime.session
        for step in range(150):
            op = str(rng.choice(["L", "I", "S", "Y", "stop", "stop", "stale", "empty_stop", "dup", "judge", "start", "started"]))
            counter += 1
            if op in "LISY":
                engine.say("はい、そうですね。")
                engine.decisions.append({"L": ACT_LISTEN, "I": ACT_IDLE, "S": ACT_SPEAK, "Y": ACT_YIELD}[op])
                ws.send_bytes(_step(counter))
                seen: list[dict] = []
                msg = _until(ws, "decision", seen)
                if msg["decision"] == ACT_SPEAK:  # why not `session.playing`: the reply may already be over
                    done = _until(ws, "reply.done", seen)
                    playback = done.get("playback_id") or f"u{done['utterance_id']}"
                engine.generation.clear()
            elif op in ("stop", "dup", "stale", "empty_stop"):
                pid = {"stop": playback or "", "dup": playback or "", "stale": "u999", "empty_stop": ""}[op]
                before = (list(engine.slots), [(t.user_text, t.ai_text) for t in session.history])
                ws.send_json({"type": "playback.stopped", "playback_id": pid, "spokenPrefix": "はい", "triggeredByYield": bool(rng.integers(0, 2))})
                _until(ws, "listening.resumed")
                if op == "dup":
                    after_first = (list(engine.slots), [(t.user_text, t.ai_text) for t in session.history])
                    ws.send_json({"type": "playback.stopped", "playback_id": pid, "spokenPrefix": "はい"})
                    _until(ws, "listening.resumed")
                    assert (list(engine.slots), [(t.user_text, t.ai_text) for t in session.history]) == after_first, "a repeated stop changed state"
                if op == "stale":
                    assert (list(engine.slots), [(t.user_text, t.ai_text) for t in session.history]) == before, "a stale stop changed state"
                playback = None if op in ("stop", "dup") else playback
            elif op == "judge":
                engine.say("コメントへの返事です。")
                assert client.post("/v1/judge", json={"user_text": "コメント"}).status_code == 200
                engine.generation.clear()
            elif op == "start":
                ws.send_json({"type": "session.start", "system_text": "固定"})
                _until(ws, "session.ready")
                playback = None
            else:
                ws.send_json({"type": "playback.started", "playback_id": "t1", "text": "配信の返事です。", "userText": "コメ"})
                msg = ws.receive_json()
                while msg["type"] not in ("playback.accepted", "playback.rejected"):
                    msg = ws.receive_json()
                playback = "t1" if msg["type"] == "playback.accepted" else playback
            assert engine.violations == [] and engine.literal_pad_decodes == 0, (step, op)
            assert session.trace_tokens() == engine.expected_trace(), (step, op)
            raw = sum(t.user_text is None for t in session.history)
            assert len(engine.audio_blocks()) in (raw, raw + 1), (step, op, raw)
            assert engine.cur_pos <= engine.cfg.n_ctx


# --------------------------------------------------------------------------- cut-off reply x audio window
from test_server_runtime import _Wire, wire  # noqa: E402,F401  (fixture)
from tofu_duplex.server import create_app as _create_app  # noqa: E402


@pytest.mark.parametrize("cap", (None, 1, 2))
def test_amending_a_cut_off_reply_works_at_every_audio_window(wire: _Wire, cap: int | None) -> None:
    engine = _ServerEngine()
    app = _create_app(
        engine, session_cfg=SessionConfig(temperature=0.0, max_audio_history_turns=cap), stream_reply=True
    )
    with TestClient(app) as client, client.websocket_connect("/v1/duplex") as ws:
        for turn in range(3):  # fill the window first
            seen = _speak(ws, engine, 10 * turn + 1, "はい、そうです。")
            pid = "u%d" % [m for m in seen if m["type"] == "reply.done"][0]["utterance_id"]
            ws.send_json({"type": "playback.stopped", "playback_id": pid, "spokenPrefix": "はい、そうです。"})
            _until(ws, "listening.resumed")
        engine.say("こんにちは。元気ですか。")
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
        target = wire.audio_delivered + 2
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= target)
        ws.send_bytes(_step(91))
        ws.send_bytes(_step(92))
        seen = []
        yielded = _until(ws, "yield", seen)
        ws.send_json({"type": "playback.stopped", "playback_id": yielded["playback_id"], "spokenPrefix": "こん"})
        _until(ws, "listening.resumed")
        session = app.state.runtime.session
        assert session.history[-1].ai_text == "こん"
        assert [t.ai_text for t in session.history][:-1].count("こん") == 0
        _assert_kv_consistent(app, engine)


# --------------------------------------------------------------------------- wire framing
def _heard_through_the_wire(chunks: list[bytes]) -> list[bytes]:
    engine = _ServerEngine()
    engine.decisions.extend([ACT_LISTEN] * 8)
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for chunk in chunks:
            ws.send_bytes(chunk)
        ws.send_json({"type": "client.metric", "event": "barrier"})
        ws.send_json({"type": "session.config", "system_text": "固定"})  # replies only after every earlier message
        # session.config resets the stream, so read the push log of the engine before it is cleared.
        _until(ws, "session.ready")
        return list(engine.push_log)


def test_the_same_pcm_bytes_give_the_same_audio_however_the_client_cuts_them() -> None:
    pcm = _bytes(pcm_tick(3, 2 * FRAMES_PER_STEP))
    whole = _heard_through_the_wire([pcm])
    odd_cut = _heard_through_the_wire([pcm[:1001], pcm[1001:]])
    assert len(whole) > 0
    assert odd_cut == whole, "a message that ends in the middle of a sample shifts every later sample"


class _VariedReplyHarness(Harness):
    """`Harness` whose replies vary, so that the dodge and copy quarantines fire during the walk."""

    texts = ("ノイズだけで聞き取れませんでした。", "今日はいい天気ですね。", "今日はいい天気ですね。", "うん。", "そうなんですね、面白いです。")
    pick = 0

    def _reply(self) -> None:
        text = self.texts[self.pick % len(self.texts)]
        self.engine.generation.extend([self.engine.tokenize(c)[0] for c in text] + [TURN_END])
        self.reply = self.session.generate_reply().text
        assert self.reply == text
        self.session.enter_playing(user_turn_text=None, user_audio_n_tokens=len(self.span), ai_text=self.reply)
        from fsm_harness import _Turn, Ref  # noqa: PLC0415

        self.turns.append(_Turn(list(self.span)))
        self.span, self.playing, self.onset = [], [], None
        self.ref = Ref(mode="play", asr_done=False)


@pytest.mark.parametrize("seed", range(12))
def test_random_walk_with_quarantine_keeps_kv_history_and_audio_consistent(seed: int) -> None:
    rng = np.random.default_rng(500 + seed)
    h = _VariedReplyHarness(Params(onset=1, fallback=3, max_span=int(rng.integers(3, 6)), frames_per_tick=2))
    h.session.cfg.max_audio_history_turns = [None, 1, 2][seed % 3]
    h.session.cfg.quarantine_repeat_replies = True
    h.session.cfg.ctx_soft_limit, h.session.cfg.ctx_trim_target = 110, 55
    h.session.start()
    history_audio: list[list[bytes]] = []
    seen = 0
    for _ in range(300):
        action = str(rng.choice(h.actions()))
        if action == "asr":
            continue
        if action == "reply":
            h.pick = int(rng.integers(0, 50))
        h.apply(action, check=False)
        if len(h.turns) > seen:
            history_audio.append(h.turns[-1].audio)
            seen = len(h.turns)
        _walk_invariants(h, history_audio)
    assert h.session.quarantined_turns > 0, "the walk never reached the quarantine"


# --------------------------------------------------------------------------- one session, one connection
def test_work_of_a_replaced_connection_never_reaches_the_new_callers_session() -> None:
    from tofu_duplex.server import DuplexRuntime, SessionTaken  # noqa: PLC0415

    engine = _ServerEngine()
    runtime = DuplexRuntime(engine)
    old = runtime.take_over()
    new = runtime.take_over()
    before, ran = list(engine.slots), []
    with pytest.raises(SessionTaken):
        runtime.run_recovering("reply", lambda: ran.append("old"), old)
    assert ran == [] and list(engine.slots) == before
    assert runtime.guard_counts["recovery"] == 0
    assert runtime.run_recovering("step", lambda: "ok", new) == ("ok", False)


def test_the_older_of_two_sockets_is_closed_when_it_speaks() -> None:
    from starlette.websockets import WebSocketDisconnect  # noqa: PLC0415

    engine = _ServerEngine()
    _, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as old, client.websocket_connect("/v1/duplex") as new:
        old.send_bytes(_step(1))
        with pytest.raises(WebSocketDisconnect) as closed:
            old.receive_json()
        assert closed.value.code == 4001
        assert engine.live_frames() == 0, "the old socket's audio reached the session"
        _speak(new, engine, 2, "はい。")
