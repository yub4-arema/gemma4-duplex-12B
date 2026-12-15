"""Regressions for the /talk, reply-streaming, silence-guard and playback-boundary changes.

CPU only: strict fake KV engine, a local stand-in TTS server, and no private session state.
The `xfail(strict=True)` tests pin defects found by the audit; each turns red once the defect is fixed.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from test_server_runtime import (  # noqa: E402, F401
    FRAMES_PER_STEP,
    _ServerEngine,
    _Wire,
    _assert_kv_consistent,
    _bytes,
    _speak,
    _step,
    _until,
    wire,
)
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    TURN_END,
    sample_next_token,
)
from tofu_duplex.server import (  # noqa: E402
    DEFAULT_TALK_PROMPT,
    STEP_SAMPLES,
    GuardConfig,
    SentenceCutter,
    create_app,
)
from tofu_duplex.session import SessionConfig, _sample_reply_token  # noqa: E402

SILENCE = _bytes(np.zeros(STEP_SAMPLES, dtype=np.float32))


def _app(engine: _ServerEngine, onset: int = 1, stream: bool = False, **guard: object):
    app = create_app(
        engine,
        session_cfg=SessionConfig(temperature=0.0, speech_onset_confirm_ticks=onset),
        guard_cfg=GuardConfig(**guard),
        stream_reply=stream,
    )
    return app, TestClient(app)


def _tick(ws, engine: _ServerEngine, act: int, audio: bytes) -> dict:
    """One 240 ms step with a scripted probe answer; returns the decision message."""
    engine.decisions.append(act)
    ws.send_bytes(audio)
    return _until(ws, "decision")


def _silent_ticks(ws, engine: _ServerEngine, act: int, n: int) -> list[dict]:
    """Up to `n` silent steps, stopping at the first `ACT_SPEAK` (its reply is drained)."""
    seen: list[dict] = []
    for _ in range(n):
        engine.say("はい。")
        msg = _tick(ws, engine, act, SILENCE)
        seen.append(msg)
        if msg["decision"] == ACT_SPEAK:
            _until(ws, "reply.done")
            break
    engine.generation.clear()
    engine.decisions.clear()
    return seen


def _stop(ws, spoken: str = "はい。") -> dict:
    ws.send_json({"type": "playback.stopped", "spokenPrefix": spoken})
    return _until(ws, "listening.resumed")


# ---------------------------------------------------------------------------
# 1. Backchannels are not carried over the end of the playback (02518af, 598a87c)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("onset", (1, 2))
def test_ended_backchannel_is_not_answered_after_the_playback(onset: int) -> None:
    engine = _ServerEngine()
    app, client = _app(engine, onset=onset, silence_ticks=3)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _speak(ws, engine, 1, "はい。")
        for i in range(onset):
            _tick(ws, engine, ACT_LISTEN, _step(10 + i))
        _tick(ws, engine, ACT_IDLE, _step(20))  # the backchannel ends while the reply plays on
        _stop(ws)
        session = app.state.runtime.session
        assert session.speech_seen_in_span is False
        # The probe still answers LISTEN to silence: the guard must not turn that into a reply.
        seen = _silent_ticks(ws, engine, ACT_LISTEN, 14)
        assert ACT_SPEAK not in [m["decision"] for m in seen]
        assert [m["name"] for m in seen[1:]] == ["ACT_IDLE"] * 13
        assert session.speech_seen_in_span is False
        assert len(session.history) == 1
        _assert_kv_consistent(app, engine)


@pytest.mark.parametrize("onset", (1, 2))
def test_speech_still_running_at_the_end_of_playback_is_answered(onset: int) -> None:
    """Negative control for the test above: the guard keeps `heard` when speech is carried over."""
    engine = _ServerEngine()
    app, client = _app(engine, onset=onset, silence_ticks=3)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _speak(ws, engine, 1, "はい。")
        for i in range(2):
            _tick(ws, engine, ACT_LISTEN, _step(10 + i))
        _stop(ws)
        assert app.state.runtime.session.speech_seen_in_span is True
        seen = _silent_ticks(ws, engine, ACT_LISTEN, 6)
        assert seen[-1]["decision"] == ACT_SPEAK and seen[-1]["guard"] == "silence"


@pytest.mark.xfail(
    strict=True,
    reason="598a87c resets the guard although an unconfirmed run continues (onset >= 2); ae2e297 then drops it",
)
def test_speech_straddling_the_end_of_playback_is_not_lost() -> None:
    """S7: one voiced tick before the stop and one after it are a confirmed utterance."""
    engine = _ServerEngine()
    app, client = _app(engine, onset=2)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _speak(ws, engine, 1, "はい。")
        _tick(ws, engine, ACT_LISTEN, _step(10))
        _stop(ws)
        _tick(ws, engine, ACT_LISTEN, _step(11))
        assert app.state.runtime.session.speech_seen_in_span is True
        seen = _silent_ticks(ws, engine, ACT_IDLE, 14)  # P0-4 answers after 10 idle ticks
        assert ACT_SPEAK in [m["decision"] for m in seen]


@pytest.mark.xfail(
    strict=True,
    reason="`confirmed` stays set for the whole playback, so a later 1-tick blip carries the ended backchannel",
)
def test_blip_after_an_ended_backchannel_does_not_latch() -> None:
    engine = _ServerEngine()
    app, client = _app(engine, onset=2)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _speak(ws, engine, 1, "はい。")
        for act in (ACT_LISTEN, ACT_LISTEN, ACT_IDLE, ACT_LISTEN):
            _tick(ws, engine, act, _step(10))
        _stop(ws)
        assert app.state.runtime.session.speech_seen_in_span is False


# ---------------------------------------------------------------------------
# 2. LISTEN on silence before any speech is sent as IDLE (ae2e297)
# ---------------------------------------------------------------------------


def test_second_silent_tick_before_speech_is_sent_as_idle_and_unlatched() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        session = app.state.runtime.session
        first = _tick(ws, engine, ACT_LISTEN, SILENCE)
        assert first["name"] == "ACT_LISTEN" and "guard" not in first
        for _ in range(4):
            muted = _tick(ws, engine, ACT_LISTEN, SILENCE)
            assert (muted["name"], muted["raw_decision"], muted["guard"]) == (
                "ACT_IDLE",
                ACT_LISTEN,
                "pre_speech_silence",
            )
            assert session.speech_seen_in_span is False
        assert client.get("/health").json()["guard_counts"]["pre_speech_silence"] == 4
        ws.send_json({"type": "playback.started", "playback_id": "j1", "text": "はい"})
        assert _until(ws, "playback.accepted")["playback_id"] == "j1"
        _assert_kv_consistent(app, engine)


def test_one_quiet_tick_does_not_mute_an_utterance() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        names = [_tick(ws, engine, ACT_LISTEN, audio)["name"] for audio in (_step(1), SILENCE, _step(2))]
        # Two voiced ticks mark the span as heard: later silence stays LISTEN.
        names += [_tick(ws, engine, ACT_LISTEN, a)["name"] for a in (_step(3), SILENCE, SILENCE, SILENCE)]
        assert names == ["ACT_LISTEN"] * 7
        assert app.state.runtime.session.speech_seen_in_span is True


def test_speak_on_silence_after_a_short_utterance_still_passes() -> None:
    engine = _ServerEngine()
    _app_, client = _app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _tick(ws, engine, ACT_LISTEN, _step(1))
        _tick(ws, engine, ACT_LISTEN, SILENCE)
        engine.say("はい。")
        assert _tick(ws, engine, ACT_SPEAK, SILENCE)["name"] == "ACT_SPEAK"
        _until(ws, "reply.done")


# ---------------------------------------------------------------------------
# 3. SentenceCutter and reply streaming (6f75bbe)
# ---------------------------------------------------------------------------

_TAG = re.compile(r"\[(?:motion|expr):[^\]]*\]")


def _reference_cut(chunks: list[str]) -> list[str]:
    """Port of `Tofu/apps/aituber/lib/live/sentences.ts`, which Tofu feeds with tag-free text."""
    pending, first, out = "", True, []
    for chunk in chunks:
        pending += chunk
        while pending:
            found = re.search("[。！？!?\n]", pending)
            punctuation = found.start() if found else -1
            comma = pending.find("、")
            early = first and comma >= 11 and (punctuation < 0 or comma < punctuation)
            end = comma if early else punctuation
            if end < 0:
                break
            if not early and pending[end] in "！？!?":
                while end + 1 < len(pending) and pending[end + 1] in "！？!?":
                    end += 1
            sentence, pending = pending[: end + 1].strip(), pending[end + 1 :]
            if sentence:
                out.append(sentence)
                first = False
    if pending.strip():
        out.append(pending.strip())
    return out


def _cut(chunks: list[str]) -> list[str]:
    cutter = SentenceCutter()
    return [s for c in chunks for s in cutter.push(c)] + cutter.flush()


@pytest.mark.parametrize("seed", range(20))
def test_sentence_cutter_matches_tofu_on_random_streams(seed: int) -> None:
    rng = np.random.default_rng(seed)
    alphabet = list("あいうえおかき") + ["、", "。", "！", "？", "!", "?", "\n", " "]
    for _ in range(100):
        text = "".join(rng.choice(alphabet) for _ in range(int(rng.integers(0, 60))))
        cuts = sorted(int(c) for c in rng.integers(0, len(text) + 1, size=8))
        chunks = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        assert _cut(chunks) == _reference_cut(chunks), chunks


@pytest.mark.parametrize("length,early", ((10, False), (11, True), (12, True)))
def test_first_sentence_is_cut_at_a_comma_after_11_characters(length: int, early: bool) -> None:
    head = "あ" * length + "、"
    assert SentenceCutter().push(head + "いい") == ([head] if early else [])


def test_comma_cut_applies_to_the_first_sentence_only_and_ignores_avatar_tags() -> None:
    cutter = SentenceCutter()
    assert cutter.push("はい。" + "あ" * 20 + "、") == ["はい。"]
    assert cutter.flush() == ["あ" * 20 + "、"]
    tagged = "[motion:nod][expr:smile]" + "あ" * 10 + "、"
    assert SentenceCutter().push(tagged) == []
    assert SentenceCutter().push("[motion:nod]" + "あ" * 11 + "、") == ["[motion:nod]" + "あ" * 11 + "、"]
    assert len(_TAG.sub("", tagged)) == 11  # ten characters and the comma


def test_streamed_reply_sends_start_deltas_clauses_and_done_in_order() -> None:
    engine = _ServerEngine()
    app, client = _app(engine, stream=True)
    reply = "こんにちは。元気ですか？またね"
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen = _speak(ws, engine, 1, reply)[1:]  # after the decision
        kinds = [m["type"] for m in seen]
        assert kinds[0] == "reply.start" and kinds[-1] == "reply.done"
        assert seen[0]["playback_id"] == "u1"
        deltas = [m for m in seen if m["type"] == "reply.delta"]
        assert "".join(m["delta"] for m in deltas) == reply == seen[-1]["text"]
        clauses = [m for m in seen if m["type"] == "clause"]
        assert [(m["index"], m["text"], m["playback_id"]) for m in clauses] == [
            (0, "こんにちは。", "u1"),
            (1, "元気ですか？", "u1"),
            (2, "またね", "u1"),
        ]
        # A sentence is sent as soon as it closes, not after the whole reply.
        assert kinds.index("clause") < len(kinds) - 1 - kinds[::-1].index("reply.delta")
        _assert_kv_consistent(app, engine)


CUT_REPLY = "こんにちは。元気ですか。"


def _barge_in_mid_reply(ws, engine: _ServerEngine, wire: _Wire) -> list[dict]:
    engine.say(CUT_REPLY)
    engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
    engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
    ws.send_bytes(_step(1))
    ws.send_bytes(_step(2))
    seen: list[dict] = []
    _until(ws, "yield", seen)
    return seen


def test_in_generation_barge_in_of_a_streamed_reply_records_what_was_heard(wire: _Wire) -> None:
    engine = _ServerEngine()
    app, client = _app(engine, stream=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen = _barge_in_mid_reply(ws, engine, wire)
        yielded = seen[-1]
        assert (yielded["reason"], yielded["playback_id"]) == ("in_gen_barge_in", "u1")
        kinds = [m["type"] for m in seen]
        assert "reply.done" not in kinds
        assert kinds.index("reply.start") < kinds.index("reply.delta") < kinds.index("yield")
        session = app.state.runtime.session
        assert session.history[-1].ai_text == ""
        blocks = [list(b) for b in engine.audio_blocks()]

        ws.send_json({"type": "playback.stopped", "playback_id": "u1", "spokenPrefix": "こん"})
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert session.history[-1].ai_text == "こん"
        assert "こん" in engine.kv_text() and "こんに" not in engine.kv_text()
        assert engine.audio_blocks() == blocks  # the turn's audio and the barge-in are both kept

        # The same stop again must not rewrite the history.
        ws.send_json({"type": "playback.stopped", "playback_id": "u1", "spokenPrefix": "べつ"})
        _until(ws, "listening.resumed")
        assert session.history[-1].ai_text == "こん"
        _assert_kv_consistent(app, engine)


def test_late_stop_of_a_cut_off_reply_does_not_touch_the_next_one(wire: _Wire) -> None:
    engine = _ServerEngine()
    app, client = _app(engine, stream=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _barge_in_mid_reply(ws, engine, wire)
        engine.generation.clear()  # the tokens the cut-off reply never reached
        _speak(ws, engine, 3, "うん。")
        ws.send_json({"type": "playback.stopped", "playback_id": "u1", "spokenPrefix": "こん"})
        _until(ws, "listening.resumed")
        session = app.state.runtime.session
        assert [t.ai_text for t in session.history] == ["", "うん。"] and session.playing
        _assert_kv_consistent(app, engine)


# ---------------------------------------------------------------------------
# 3b. Silence during playback and generation (308ac76, 3f383b0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("guarded", (True, False))
def test_silent_tick_never_yields_the_playback_when_guarded(guarded: bool) -> None:
    engine = _ServerEngine()
    app, client = _app(engine, playing_silence_guard=guarded)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _speak(ws, engine, 1, "はい。")
        msg = _tick(ws, engine, ACT_YIELD, SILENCE)
        if guarded:
            assert (msg["name"], msg["raw_decision"], msg["guard"]) == ("ACT_IDLE", ACT_YIELD, "playing_silence")
        else:
            assert msg["name"] == "ACT_YIELD"
            _until(ws, "yield")
        assert _tick(ws, engine, ACT_YIELD, _step(2))["name"] == "ACT_YIELD"


@pytest.mark.parametrize("skip", (True, False))
def test_silence_during_generation_spends_no_probe_when_skipping(wire: _Wire, skip: bool) -> None:
    engine = _ServerEngine()
    app, client = _app(engine, in_gen_silence_skip=skip)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say(CUT_REPLY)
        engine.decisions.extend([ACT_SPEAK] + ([] if skip else [ACT_IDLE]))
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_bytes(SILENCE)
        done = _until(ws, "reply.done")
        assert done["text"] == CUT_REPLY and not engine.decisions  # an extra probe would raise
        # The silent audio is kept: it is part of the playback span that follows.
        assert len(engine.audio_blocks()[-1]) == FRAMES_PER_STEP
        _assert_kv_consistent(app, engine)


# ---------------------------------------------------------------------------
# 4. Top-4096 sampling against the full-vocabulary sort (d416523)
# ---------------------------------------------------------------------------

VOCAB = 12_000


def _both(logits: np.ndarray, seed: int, temperature: float = 0.7, top_p: float = 0.9, recent=(), forbidden=()):
    forbidden = np.asarray(forbidden, dtype=np.int64)
    kw = dict(temperature=temperature, top_p=top_p, repeat_penalty=1.15, repeat_last_n=64)
    full = sample_next_token(
        logits.copy(), forbidden_ids=forbidden, recent_token_ids=recent, rng=np.random.default_rng(seed), **kw
    )
    fast = _sample_reply_token(
        logits.copy(), forbidden_ids=forbidden, recent_token_ids=recent, rng=np.random.default_rng(seed), **kw
    )
    return full, fast


@pytest.mark.parametrize("scale", (0.05, 1.0, 4.0, 12.0))  # near-flat (full fallback) to very peaked
@pytest.mark.parametrize("temperature,top_p", ((0.7, 0.9), (1.5, 0.99), (0.0, 0.9), (0.2, 0.5)))
def test_candidate_sampling_picks_the_same_token(scale: float, temperature: float, top_p: float) -> None:
    rng = np.random.default_rng([int(scale * 100), int(temperature * 10), int(top_p * 100)])
    for seed in range(25):
        logits = (scale * rng.standard_normal(VOCAB)).astype(np.float32)
        top = np.argsort(logits)[-200:]
        recent = [int(t) for t in rng.choice(top, 20)]
        forbidden = [-1, VOCAB + 5, *(int(t) for t in top[-3:]), *range(30)]
        full, fast = _both(logits, seed, temperature, top_p, recent, forbidden)
        assert full == fast, seed


@pytest.mark.xfail(
    strict=True,
    reason="top_p=1.0: the candidate sum can exceed the total by 1 ulp, which sends it to the candidate path",
)
def test_candidate_sampling_with_top_p_one_in_a_peaked_distribution() -> None:
    rng = np.random.default_rng(1)
    pairs = [_both((12.0 * rng.standard_normal(VOCAB)).astype(np.float32), seed, top_p=1.0) for seed in range(200)]
    assert [f for f, _ in pairs] == [c for _, c in pairs]


@pytest.mark.parametrize("vocab", (1, 4095, 4096, 4097))
def test_candidate_sampling_at_the_vocabulary_boundary(vocab: int) -> None:
    rng = np.random.default_rng(vocab)
    for seed in range(20):
        full, fast = _both((3.0 * rng.standard_normal(vocab)).astype(np.float32), seed)
        assert full == fast


def test_candidate_sampling_when_every_candidate_is_forbidden_or_not_finite() -> None:
    logits = np.linspace(-5.0, 5.0, VOCAB, dtype=np.float32)
    forbidden = range(VOCAB - 5000, VOCAB)
    for seed in range(10):
        full, fast = _both(logits, seed, forbidden=forbidden)
        assert full == fast and fast < VOCAB - 5000
    for bad in (np.nan, np.inf, -np.inf):
        poisoned = logits.copy()
        poisoned[VOCAB - 1] = bad
        full, fast = _both(poisoned, 3)
        assert full == fast


@pytest.mark.xfail(strict=True, reason="ties at the 4096th logit inside the nucleus: argpartition keeps any subset")
def test_candidate_sampling_with_ties_at_the_cut() -> None:
    logits = np.full(VOCAB, -100.0, dtype=np.float32)
    logits[:6000] = 1.0
    pairs = [_both(logits, seed, top_p=0.5) for seed in range(50)]
    assert [f for f, _ in pairs] == [c for _, c in pairs]


@pytest.mark.xfail(strict=True, reason="top_p=0 disables truncation in the full sort but not among candidates")
def test_candidate_sampling_with_top_p_zero() -> None:
    logits = np.random.default_rng(1).standard_normal(VOCAB).astype(np.float32)
    pairs = [_both(logits, seed, top_p=0.0) for seed in range(50)]
    assert [f for f, _ in pairs] == [c for _, c in pairs]


# ---------------------------------------------------------------------------
# 5. /talk, /v1/talk/default-prompt, /v1/tts (0cab02a, 945d8bd)
# ---------------------------------------------------------------------------

WAV = b"RIFF\x00\x00\x00\x00WAVEfake"


class _Tts:
    """Stand-in for speech.cpp: records each request and answers with the scripted statuses."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.statuses: list[int] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append((self.path, body))
                status = owner.statuses.pop(0) if owner.statuses else 200
                payload = WAV if status == 200 else b"nope"
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"


@pytest.fixture
def tts():
    fake = _Tts()
    thread = threading.Thread(target=fake.server.serve_forever, daemon=True)
    thread.start()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _client(tts_url: str) -> TestClient:
    return TestClient(create_app(_ServerEngine(), tts_url=tts_url))


@pytest.mark.parametrize("path", ("/talk", "/"))
def test_talk_page_is_served_and_never_injects_html(tts: _Tts, path: str) -> None:
    with _client(tts.url) as client:
        res = client.get(path)
        assert res.status_code == 200 and res.headers["content-type"].startswith("text/html")
        assert "/v1/duplex" in res.text and "/v1/tts" in res.text
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert sink not in res.text, sink


def test_default_prompt_is_plain_text(tts: _Tts) -> None:
    with _client(tts.url) as client:
        res = client.get("/v1/talk/default-prompt")
        assert res.headers["content-type"].startswith("text/plain")
        assert res.text == DEFAULT_TALK_PROMPT and "トウフ" in res.text
        assert len(res.text) <= 858  # the measured limit for audio grounding


def test_tts_strips_avatar_tags_pads_the_tail_and_passes_the_speed(tts: _Tts) -> None:
    with _client(tts.url) as client:
        res = client.post("/v1/tts", json={"text": " [motion:nod][expr:smile]こんにちは[skip] ", "speed": 1.25})
        assert (res.status_code, res.content, res.headers["content-type"]) == (200, WAV, "audio/wav")
        assert tts.requests == [
            (
                "/v1/audio/speech",
                {"input": "こんにちは、。", "voice": "tofu", "speed": 1.25, "seed": 1, "response_format": "wav"},
            )
        ]
        client.post("/v1/tts", json={"text": "はい"})
        assert tts.requests[-1][1]["speed"] == 1.0


@pytest.mark.parametrize("text", ("", "   ", "。、！？…", "♪〜", "[motion:nod]", "[skip]", "[expr:smile]。"))
def test_tts_answers_204_without_calling_the_server(tts: _Tts, text: str) -> None:
    with _client(tts.url) as client:
        res = client.post("/v1/tts", json={"text": text})
        assert (res.status_code, res.content, tts.requests) == (204, b"", [])


def test_tts_retries_a_400_at_default_speed_and_then_without_the_pad(tts: _Tts) -> None:
    tts.statuses = [400, 400]
    with _client(tts.url) as client:
        assert client.post("/v1/tts", json={"text": "あ", "speed": 1.6}).status_code == 200
    assert [(b["input"], b["speed"]) for _, b in tts.requests] == [("あ、。", 1.6), ("あ、。", 1.0), ("あ", 1.0)]


@pytest.mark.parametrize("statuses,calls", (([400, 400, 400], 3), ([500], 1), ([404], 1)))
def test_tts_errors_become_502(tts: _Tts, statuses: list[int], calls: int) -> None:
    tts.statuses = list(statuses)
    with _client(tts.url) as client:
        assert client.post("/v1/tts", json={"text": "こんにちは"}).status_code == 502
    assert len(tts.requests) == calls


def test_tts_unreachable_server_is_502() -> None:
    fake = _Tts()
    fake.server.server_close()  # the port is free again: connections are refused
    with _client(fake.url) as client:
        assert client.post("/v1/tts", json={"text": "こんにちは"}).status_code == 502


@pytest.mark.parametrize(
    "body", ({}, {"text": None}, {"text": "a", "speed": 0.49}, {"text": "a", "speed": 2.01}, {"text": "a", "speed": "x"})
)
def test_tts_rejects_bad_input(tts: _Tts, body: dict) -> None:
    with _client(tts.url) as client:
        assert client.post("/v1/tts", json=body).status_code == 422
    assert tts.requests == []


@pytest.mark.parametrize("tts_url", (None, ""))
def test_tts_disabled_reports_health_and_answers_503(tts_url: str | None) -> None:
    with TestClient(create_app(_ServerEngine(), tts_url=tts_url)) as client:
        assert client.get("/health").json()["tts_enabled"] is False
        assert client.post("/v1/tts", json={"text": "こんにちは"}).status_code == 503


def test_tts_enabled_is_reported_by_default() -> None:
    with TestClient(create_app(_ServerEngine())) as client:
        assert client.get("/health").json()["tts_enabled"] is True
