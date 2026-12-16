"""Server paths that no other test took (found by `v091/scripts/check_test_guard.py`): the runtime's recovery,
the recorder, the HTTP helpers and the WebSocket messages. Every test asserts an outcome."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from fsm_harness import StrictKVEngine  # noqa: E402
from option_c_fakes import OptionCEngine, readout_bundle  # noqa: E402
from test_server_runtime import FRAMES_PER_STEP, _ServerEngine, _app, _step, _until  # noqa: E402
from tofu_duplex import server as srv  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, TURN_END  # noqa: E402
from tofu_duplex.server import (  # noqa: E402
    DuplexRuntime,
    JudgeRequest,
    LimitConfig,
    PcmStream,
    SessionRecorder,
    _decode_pcm_bytes,
    _parse_history,
    create_app,
    make_http_asr,
    speakable_text,
    synthesize_speech,
)
from tofu_duplex.session import SessionConfig  # noqa: E402


# --------------------------------------------------------------------------- a local HTTP service
class _Service(BaseHTTPRequestHandler):
    log: list[dict] = []
    speech_refusals = 0  # how many speech requests answer 400 before one succeeds

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).log.append({"path": self.path, "body": body})
        if self.path.startswith("/fail"):
            payload = b""
            self.send_response(500)
        elif self.path.endswith("/audio/speech"):
            if type(self).speech_refusals > 0:
                type(self).speech_refusals -= 1
                self.send_response(400)
                self.end_headers()
                return
            payload = b"RIFFwav"
            self.send_response(200)
        elif self.path.endswith("/audio/transcriptions"):
            payload = json.dumps({"text": None if "/empty/" in self.path else "こんにちは"}).encode("utf-8")
            self.send_response(200)
        else:
            payload = b""
            self.send_response(404)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def service():
    _Service.log = []
    _Service.speech_refusals = 0
    httpd = HTTPServer(("127.0.0.1", 0), _Service)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}", _Service
    httpd.shutdown()
    httpd.server_close()


def test_the_asr_helper_posts_a_wav_and_returns_the_text(service) -> None:
    url, svc = service
    assert make_http_asr(url, model="m")(np.zeros(1600, dtype=np.float32)) == "こんにちは"
    assert b'name="model"' in svc.log[0]["body"] and b"RIFF" in svc.log[0]["body"]
    assert make_http_asr(url + "/")(np.zeros(1600, dtype=np.float32)) == "こんにちは"
    assert b'name="model"' not in svc.log[1]["body"]
    assert make_http_asr(url + "/empty")(np.zeros(1600, dtype=np.float32)) == ""  # nothing was recognised


@pytest.mark.parametrize("refusals, posts", ((0, 1), (1, 2), (2, 3)))
def test_speech_is_retried_after_a_400_with_the_default_speed_and_then_without_the_pad(service, refusals: int, posts: int) -> None:
    url, svc = service
    svc.speech_refusals = refusals
    assert synthesize_speech(url, "こんにちは", 1.8) == b"RIFFwav"
    sent = [json.loads(e["body"]) for e in svc.log]
    assert len(sent) == posts and sent[0]["speed"] == 1.8
    assert all(s["speed"] == 1.0 for s in sent[1:]) and (posts < 3 or sent[2]["input"] == "こんにちは")


def test_speech_that_is_refused_every_time_raises_the_last_refusal(service) -> None:
    import urllib.error

    url, svc = service
    svc.speech_refusals = 9
    with pytest.raises(urllib.error.HTTPError) as err:
        synthesize_speech(url, "こんにちは", 1.0)
    assert err.value.code == 400 and len(svc.log) == 3


def test_speech_fails_at_once_on_another_status(service) -> None:
    import urllib.error

    url, svc = service
    with pytest.raises(urllib.error.HTTPError) as err:
        synthesize_speech(url + "/fail", "こんにちは", 1.0)
    assert err.value.code == 500 and len(svc.log) == 1


@pytest.mark.parametrize("text, spoken", (("こんにちは", "こんにちは"), ("。。。", ""), ("", ""), ("[face:smile] はい", "はい")))
def test_only_text_with_a_letter_or_digit_is_spoken(text: str, spoken: str) -> None:
    assert speakable_text(text) == spoken


# --------------------------------------------------------------------------- PCM decoding
@pytest.mark.parametrize(
    "fmt, data, expected",
    (
        ("int16", b"", []),
        ("int16", np.array([16384, -16384], "<i2").tobytes() + b"\x01", [0.5, -0.5]),  # a stray byte is dropped
        ("int16", np.array([16384], "<i2").tobytes(), [0.5]),
        ("f32", np.array([0.25, -0.5], "<f4").tobytes() + b"\x01\x02", [0.25, -0.5]),
        (" Float32 ", np.array([0.25], "<f4").tobytes(), [0.25]),
    ),
)
def test_pcm_bytes_decode_whole_samples_only(fmt: str, data: bytes, expected: list[float]) -> None:
    assert _decode_pcm_bytes(data, fmt).tolist() == expected


@pytest.mark.parametrize("fmt, width", (("int16", 2), ("f32", 4), ("FLOAT32", 4)))
def test_a_sample_cut_between_two_messages_is_joined(fmt: str, width: int) -> None:
    raw = (np.array([0.5, -0.25], "<f4").tobytes() if width == 4 else np.array([16384, -8192], "<i2").tobytes())
    stream = PcmStream()
    first = stream.decode(raw[: width + 1], fmt)
    second = stream.decode(raw[width + 1 :], fmt)
    assert first.tolist() == [0.5] and second.tolist() == [-0.25]
    stream.decode(raw[:1], fmt)
    stream.reset()
    assert stream.decode(raw[:width], fmt).tolist() == [0.5]


def test_history_entries_are_read_with_their_defaults() -> None:
    assert _parse_history(None) == [] and _parse_history([]) == []
    full, bare = _parse_history(
        [
            {"user_text": "やあ", "ai_text": "どうも", "evt_id": 11, "ai_action_id": 12},
            {"user_audio_n_tokens": 3, "user_audio_path": "a.wav", "ai_text": None},
        ]
    )
    assert (full.user_text, full.ai_text, full.evt_id, full.ai_action_id) == ("やあ", "どうも", 11, 12)
    assert (bare.ai_text, bare.evt_id, bare.ai_action_id, bare.user_audio_n_tokens, bare.user_audio_path) == ("", 10, None, 3, "a.wav")


# --------------------------------------------------------------------------- the recorder
def test_the_recorder_writes_every_kind_of_entry_and_survives_bad_input(tmp_path: Path) -> None:
    rec = SessionRecorder(tmp_path)
    assert rec.new_connection() == 1 and rec.new_connection() == 2
    (tmp_path / "mic_conn3.wav").write_bytes(b"")
    assert rec.new_connection() == 4  # a number whose wav already exists is skipped
    rec.event("session.start", conn=1, system_text_len=3, system_text_head="a\nb", audio_constraints={"echo": True})
    rec.event("session.config", conn=1, system_text_len=0, audio_constraints=None)
    rec.event("reply.done", conn=1, utterance_id=1, text="はい", stopped_reason="eog", interrupted=True, gen_ms=5)
    rec.event("reply.done", conn=1, utterance_id=2, text="ええ", stopped_reason="eog", interrupted=False, gen_ms=5)
    rec.event("transcript.ready", conn=1, utterance_id=1, text="こんにちは")
    rec.event("yield", conn=1, reason="barge_in", playback_id="u1")
    rec.event("playback.stopped", conn=1, playback_id="u1", spokenPrefix="は", triggeredByYield=True)
    rec.event("playback.stopped", conn=1, playback_id="u2", spokenPrefix="", triggeredByYield=False)
    rec.event("client.metric", conn=1, name="x")  # in the events file, not in the conversation
    loop: dict = {}
    loop["me"] = loop
    rec.event("broken", conn=1, payload=loop)  # cannot be written as JSON: dropped, the run goes on
    rec.mic(1, np.array([0.5, -0.5], dtype=np.float32))
    rec.mic(1, np.array([0.25], dtype=np.float32))
    wav = rec.tts_wav(b"RIFFx")
    assert wav == "tts/tts_0001.wav" and (tmp_path / wav).read_bytes() == b"RIFFx"
    (tmp_path / "tts" / "tts_0002.wav").write_bytes(b"old")
    assert rec.tts_wav(b"y") == "tts/tts_0003.wav"  # an existing file is never overwritten
    rec.end_connection(1)
    rec.end_connection(1)  # a second end finds nothing to close
    rec.mic(5, np.array([0.1], dtype=np.float32))  # left open: close() ends it
    rec.close()
    rec.event("late", conn=1)  # after close: nothing is written, nothing raises
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["type"] for e in events][:3] == ["session.start", "session.config", "reply.done"] and "late" not in {e["type"] for e in events}
    md = (tmp_path / "conversation.md").read_text(encoding="utf-8")
    assert "音声加工: echo=True" in md and "interrupted" in md and "**ユーザー** u1: こんにちは" in md
    assert "割り込みで停止" in md and "再生終了" in md and "yield(barge_in, u1)" in md and "client.metric" not in md
    import wave

    with wave.open(str(tmp_path / "mic_conn1.wav")) as w:
        assert w.getnframes() == 3 and w.getframerate() == 16000
    assert (tmp_path / "mic_conn5.wav").exists()


def test_the_recorder_survives_a_microphone_file_and_a_tts_folder_it_cannot_write(tmp_path: Path) -> None:
    rec = SessionRecorder(tmp_path)
    (tmp_path / "mic_conn1.wav").mkdir()  # a folder where the file should go
    rec.mic(1, np.array([0.5], dtype=np.float32))
    rec.mic(2, np.array([0.5], dtype=np.float32))  # the failure of one connection's file does not stop another
    assert (tmp_path / "mic_conn2.wav").exists()
    (tmp_path / "tts").rmdir()
    (tmp_path / "tts").write_text("not a folder", encoding="utf-8")  # a file where the folder should be
    assert rec.tts_wav(b"x") is None
    with pytest.raises(TypeError):
        rec.tts_wav("not bytes")  # a mistake of the caller is not a disk failure and is not hidden
    rec.close()


# --------------------------------------------------------------------------- the runtime
from test_session_gaps import _Failing  # noqa: E402


def test_a_connection_whose_session_cannot_start_rebuilds_it_and_a_second_failure_falls_back_to_no_history() -> None:
    engine = _Failing()
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0))
    runtime.ensure_ready()
    engine.fail = 1
    assert runtime.take_over() == 1 and runtime.limit_counts["recovery"] == 1
    engine.fail = 2  # the rebuild itself fails once more
    assert runtime.take_over() == 2 and runtime.limit_counts["recovery"] == 2
    assert runtime.session is not None and runtime.session.history == [] and engine.violations == []


def test_recovery_keeps_the_recent_text_turns_only_when_asked_to() -> None:
    from tofu_duplex.protocol import HistoryTurn

    turns = [HistoryTurn(user_text=f"q{i}", ai_text=f"a{i}") for i in range(4)]
    for keep, kept in ((2, ["q2", "q3"]), (0, []), (9, ["q0", "q1", "q2", "q3"])):
        engine = _Failing()
        runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0), limits=LimitConfig(recovery_history_turns=keep))
        runtime.ensure_ready()
        assert runtime.session is not None
        runtime.session.history = turns
        runtime.recover("test")
        assert [t.user_text for t in runtime.session.history] == kept


def test_work_that_fails_for_another_reason_is_not_taken_for_a_decode_failure() -> None:
    runtime = DuplexRuntime(StrictKVEngine(), session_cfg=SessionConfig(temperature=0.0))
    mine = runtime.take_over()

    def boom() -> None:
        raise KeyError("not a decode failure")

    with pytest.raises(KeyError):
        runtime.run_recovering("step", boom, mine)
    assert runtime.limit_counts["recovery"] == 0
    assert runtime.run_recovering("step", lambda: 5, mine) == (5, False)
    with pytest.raises(srv.SessionTaken):
        runtime.run_recovering("step", lambda: 5, mine + 1)


def test_a_judge_turn_takes_the_prompt_the_history_and_the_thought_note() -> None:
    engine = _ServerEngine()
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0))
    engine.say("はい。")
    res = runtime.run_judge(
        JudgeRequest(
            user_text="コメント", system_text="別の指示", thought="考え中", history=[{"user_text": "やあ", "ai_text": "どうも"}]
        )
    )
    assert res.text == "はい。" and res.skipped is False
    assert runtime.session is not None and runtime.session.system_text == "別の指示"
    assert [t.user_text for t in runtime.session.history] == ["やあ"]
    engine.say("[skip]")
    assert runtime.run_judge(JudgeRequest(user_text="次")).skipped is True


def test_a_judge_turn_that_fails_for_another_reason_is_raised_untouched() -> None:
    class Odd(StrictKVEngine):
        armed = False

        def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
            if self.armed:
                raise KeyError("odd")
            return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    engine = Odd()
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0))
    runtime.ensure_ready()
    engine.armed = True
    with pytest.raises(KeyError):
        runtime.run_judge(JudgeRequest(user_text="こんにちは"))
    assert runtime.judge_recoveries == 0


def test_a_judge_turn_whose_retry_fails_too_leaves_a_usable_session() -> None:
    class FailsOnTheComment(StrictKVEngine):
        armed = 0

        def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
            if self.armed and self.tokenize("コ")[0] in list(tokens):
                self.armed -= 1
                raise RuntimeError("the batch does not fit")
            return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    engine = FailsOnTheComment()
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0))
    runtime.ensure_ready()
    engine.armed = 3  # the turn, its retry, and the retry after the rebuild
    with pytest.raises(RuntimeError):
        runtime.run_judge(JudgeRequest(user_text="コメント"))
    assert runtime.judge_recoveries == 2 and runtime.limit_counts["recovery"] == 2
    engine.generation.extend([engine.tokenize(c)[0] for c in "どうも"] + [TURN_END])
    assert runtime.run_judge(JudgeRequest(user_text="コメント")).text == "どうも"


def test_closing_a_runtime_asks_the_engine_to_close_only_if_it_can() -> None:
    class Closes(StrictKVEngine):
        closed = 0

        def close(self) -> None:
            self.closed += 1

    engine = Closes()
    runtime = DuplexRuntime(engine)
    runtime.ensure_ready()
    runtime.close()
    assert engine.closed == 1
    DuplexRuntime(StrictKVEngine()).close()  # no `close` on the engine, and none was ever built
    never_built = DuplexRuntime(lambda: Closes())
    never_built.close()
    assert never_built.session is None


def test_a_runtime_with_a_probe_takes_its_calibration_and_reports_the_mode(tmp_path: Path) -> None:
    probe = OptionCProbe(readout_bundle(tmp_path))
    runtime = DuplexRuntime(OptionCEngine(), probe=probe)
    info = runtime.health_info()
    assert info["mode"] == "option_c" and info["limit_counts"].get("recovery", 0) == 0 and info["quarantined_turns"] == 0
    assert runtime.session is not None and runtime.session.cfg.listening_bias == dict(probe.listening_bias) and runtime.session.cfg.playing_bias == dict(probe.playing_bias)


# --------------------------------------------------------------------------- HTTP
def test_a_judge_request_is_refused_when_it_is_empty_or_its_history_is_unreadable() -> None:
    engine = _ServerEngine()
    app, client = _app(engine)
    with client:
        assert client.post("/v1/judge", json={"user_text": "  "}).status_code == 400
        bad = client.post("/v1/judge", json={"user_text": "こんにちは", "history": [{"evt_id": "x"}]})
        assert bad.status_code == 400 and "bad history" in bad.json()["detail"]
        engine.say("はい。")
        ok = client.post("/v1/judge", json={"user_text": "こんにちは", "system_text": "指示"})
        assert ok.status_code == 200 and ok.json()["text"] == "はい。"


def test_tts_is_off_refused_empty_or_a_wav_and_each_is_recorded(tmp_path: Path, service) -> None:
    url, _svc = service
    engine = _ServerEngine()
    off = TestClient(create_app(engine, tts_url=None))
    with off:
        assert off.post("/v1/tts", json={"text": "こんにちは"}).status_code == 503
        assert off.get("/health").json()["tts_enabled"] is False
    log = tmp_path / "log"
    on = TestClient(create_app(_ServerEngine(), tts_url=url, log_dir=log))
    with on:
        assert on.get("/health").json()["tts_enabled"] is True
        wav = on.post("/v1/tts", json={"text": "こんにちは"})
        assert wav.status_code == 200 and wav.content == b"RIFFwav"
        assert on.post("/v1/tts", json={"text": "。。。"}).status_code == 204
    broken = TestClient(create_app(_ServerEngine(), tts_url=url + "/fail", log_dir=log))
    with broken:
        assert broken.post("/v1/tts", json={"text": "こんにちは"}).status_code == 502
    gone = TestClient(create_app(_ServerEngine(), tts_url="http://127.0.0.1:9", log_dir=log))
    with gone:
        assert gone.post("/v1/tts", json={"text": "こんにちは"}).status_code == 502
    events = [json.loads(line) for line in (log / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    tts = [e for e in events if e["type"] == "tts"]
    assert [e["status"] for e in tts] == [200, 204, 502, 502]
    assert tts[0]["wav_file"] and (log / tts[0]["wav_file"]).read_bytes() == b"RIFFwav" and tts[0]["wav_bytes"] == 7
    assert tts[1]["wav_file"] is None and tts[1]["wav_bytes"] == 0


def test_the_page_and_the_default_prompt_are_served() -> None:
    app, client = _app(_ServerEngine())
    with client:
        assert client.get("/talk").status_code == 200 and client.get("/").status_code == 200
        assert client.get("/v1/talk/default-prompt").text == srv.DEFAULT_TALK_PROMPT


def test_main_builds_the_app_from_its_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import uvicorn

    ran: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: ran.update(app=app, **kw))
    base = ["--model", "m.gguf", "--mmproj", "p.gguf", "--port", "9999"]
    assert srv.main([*base, "--no-tts", "--asr-url", "http://127.0.0.1:1", "--max-listen-seconds", "12"]) == 0
    app = ran["app"]
    assert ran["port"] == 9999 and app.state.runtime.limits.max_listen_seconds == 12.0
    assert app.state.runtime.asr_fn is not None and app.state.runtime.probe is None
    probe_dir = readout_bundle(tmp_path)
    assert srv.main([*base, "--probe-dir", str(probe_dir)]) == 0
    assert ran["app"].state.runtime.probe is not None and ran["app"].state.runtime.asr_fn is None


# --------------------------------------------------------------------------- the WebSocket
from test_server_runtime import _Wire, wire  # noqa: E402, F401


def _ws_app(engine, **kw):
    kw.setdefault("session_cfg", SessionConfig(temperature=0.0))
    app = create_app(engine, **kw)
    return app, TestClient(app)


def _json_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_messages_that_cannot_be_read_get_an_error_and_the_connection_goes_on() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for bad in ("not json", "[1, 2]", json.dumps({"history": "text"}), json.dumps({"history": [{"evt_id": "x"}]})):
            ws.send_text(bad)
            assert _until(ws, "error")["message"].startswith("bad message")
        ws.send_text(json.dumps({"type": "no.such.message"}))  # ignored
        ws.send_text(json.dumps({}))  # no type at all: ignored
        ws.send_bytes(b"")  # nothing to hear
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        assert _until(ws, "decision")["decision"] == ACT_LISTEN


def test_a_session_start_sets_the_prompt_the_history_and_the_pcm_format_and_is_recorded(tmp_path: Path) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "system_text": "指示",
                "pcm_format": "f32",
                "audio_constraints": {"echoCancellation": True},
                "history": [{"user_text": "やあ", "ai_text": "どうも", "ai_action_id": 12}],
            }
        )
        ready = _until(ws, "session.ready")
        assert ready["pcm_format"] == "f32" and ready["sample_rate"] == 16000
        runtime = app.state.runtime
        assert runtime.session.system_text == "指示" and [t.user_text for t in runtime.session.history] == ["やあ"]
        ws.send_bytes(np.array([0.0] * 4, dtype="<f4").tobytes()[:3])  # fewer bytes than one sample: nothing to hear
        ws.send_json({"type": "session.config", "system_text": "", "pcm_format": "int16"})
        assert _until(ws, "session.ready")["pcm_format"] == "int16"
        ws.send_json({"type": "client.metric", "name": "rtt", "value": 3, "conn": 9})
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        _until(ws, "decision")
    events = _json_events(tmp_path)
    kinds = [e["type"] for e in events]
    assert kinds.count("session.start") == 1 and kinds.count("session.config") == 1 and "client.metric" in kinds
    assert next(e for e in events if e["type"] == "session.start")["audio_constraints"] == {"echoCancellation": True}
    metric = next(e for e in events if e["type"] == "client.metric")
    assert metric["name"] == "rtt" and metric["value"] == 3
    assert (tmp_path / "mic_conn1.wav").stat().st_size > 44
    assert "音声加工: echoCancellation=True" in (tmp_path / "conversation.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("snake", (False, True))
def test_a_playback_is_announced_accepted_once_and_ended_by_its_own_stop(snake: bool) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        started = {"type": "playback.started", "playback_id": "p1", "text": "コメントです"}
        started.update({"user_text": "コメント"} if snake else {"userText": "コメント"})
        ws.send_json(started)
        assert _until(ws, "playback.accepted")["playback_id"] == "p1"
        assert app.state.runtime.session.history[-1].user_text == "コメント" and app.state.runtime.session.history[-1].ai_text == "コメントです"
        ws.send_json({**started, "playback_id": "p2"})  # one is already playing
        assert _until(ws, "playback.rejected")["playback_id"] == "p2"
        ws.send_json({"type": "playback.started", "text": "x"})  # no id at all, still rejected
        assert _until(ws, "playback.rejected")["playback_id"] == ""
        ws.send_json({"type": "playback.stopped", "playback_id": "old", "spokenPrefix": "x"})  # not the one playing
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0 and app.state.runtime.session.playing
        stop = {"type": "playback.stopped", "playback_id": "p1"}
        stop.update({"spoken_prefix": "コメント", "triggered_by_yield": False} if snake else {"spokenPrefix": "コメント", "triggeredByYield": False})
        ws.send_json(stop)
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert not app.state.runtime.session.playing
        assert engine.violations == []


@pytest.mark.parametrize("snake", (False, True))
def test_what_was_heard_of_a_cut_off_reply_is_recorded_under_either_spelling(wire, snake: bool) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, stream_reply=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。今日はいい天気ですね。")
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_bytes(_step(2))
        seen: list[dict] = []
        cut = _until(ws, "yield", seen)
        assert cut["reason"] == "in_gen_barge_in"
        pid = cut.get("playback_id")
        stop = {"type": "playback.stopped", "playback_id": pid}
        stop.update({"spoken_prefix": "こんにちは"} if snake else {"spokenPrefix": "こんにちは"})
        ws.send_json(stop)
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        if pid:
            assert app.state.runtime.session.history[-1].ai_text == "こんにちは"
        assert engine.violations == []


def test_a_reply_written_while_the_client_sends_control_messages_keeps_every_message_in_order(wire, tmp_path: Path) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.extend([ACT_SPEAK] + [ACT_LISTEN] * 6)
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_json({"type": "client.metric", "name": "during"})  # does not hold audio back
        ws.send_bytes(_step(2))
        ws.send_json({"type": "playback.stopped", "playback_id": "stale"})  # waits until the reply is out
        ws.send_bytes(_step(3))  # queues behind the control message
        seen: list[dict] = []
        _until(ws, "reply.done", seen)
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert engine.violations == []
    assert any(e["type"] == "client.metric" and e.get("name") == "during" for e in _json_events(tmp_path))


def test_a_disconnect_that_follows_a_waiting_message_still_ends_the_connection_cleanly(wire) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。元気ですか。")
            engine.decisions.append(ACT_SPEAK)
            engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 1)
            ws.send_bytes(_step(1))
            ws.send_json({"type": "playback.stopped", "playback_id": "stale"})
            ws.close()
        with client.websocket_connect("/v1/duplex") as again:
            engine.decisions.append(ACT_LISTEN)
            again.send_bytes(_step(2))
            assert _until(again, "decision")["decision"] == ACT_LISTEN
    assert engine.violations == []


def test_a_transcript_is_sent_replaced_or_only_noted_and_a_silent_or_failing_asr_is_reported(tmp_path: Path) -> None:
    results = iter(["こんにちは", "", "  ", "えーと"])

    def asr(pcm: np.ndarray) -> str:
        value = next(results)
        if value == "えーと":
            raise RuntimeError("asr down")
        return value

    engine = _ServerEngine()
    app, client = _ws_app(engine, asr_fn=asr, log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen: list[dict] = []
        for n in range(4):
            engine.say("はい。")
            engine.decisions.append(ACT_SPEAK)
            ws.send_bytes(_step(n + 1))
            _until(ws, "reply.done", seen)
            ws.send_json({"type": "playback.stopped", "playback_id": f"u{n + 1}", "spokenPrefix": "はい。"})
            _until(ws, "listening.resumed", seen)
        deadline = 0
        while not any(m["type"] == "asr.error" for m in seen) and deadline < 200:
            deadline += 1
            ws.send_json({"type": "client.metric", "name": "poll"})
            engine.decisions.append(ACT_IDLE)
            ws.send_bytes(_step(50 + deadline))
            _until(ws, "decision", seen)
    types = [m["type"] for m in seen]
    transcripts = [m for m in seen if m["type"] == "transcript.ready"]
    assert [t["text"] for t in transcripts] == ["こんにちは"] and transcripts[0]["replaced"] is False
    assert "asr.error" in types and "asr down" in next(m for m in seen if m["type"] == "asr.error")["message"]
    assert app.state.runtime.session.text_history()[0].user_text == "こんにちは"


def test_a_transcript_replaces_the_audio_turn_when_the_server_is_set_to_replace_history() -> None:
    def asr(pcm: np.ndarray) -> str:
        return "遅い"

    engine = _ServerEngine()
    app, client = _ws_app(engine, asr_fn=asr, replace_history_with_asr=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        seen: list[dict] = []
        _until(ws, "transcript.ready", seen)
        done = [m for m in seen if m["type"] == "transcript.ready"][0]
        assert done["text"] == "遅い"
        assert done["replaced"] is True
        assert app.state.runtime.session.history[0].user_text == "遅い"


# --------------------------------------------------------------------------- recovery inside the socket
class _Breakable(_ServerEngine):
    """Fails the next `armed` decodes whose tokens satisfy `when`, as llama.cpp does when a batch does not fit."""

    armed = 0
    when = staticmethod(lambda tokens: False)

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        if self.armed and type(self).when(list(tokens)):
            self.armed -= 1
            raise RuntimeError("the batch does not fit")
        return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)


def _breakable(engine: _Breakable, ch: str | None = None, ids: tuple[int, ...] = ()) -> None:
    mark = engine.tokenize(ch)[0] if ch else None
    type(engine).when = staticmethod(lambda tokens: (mark is not None and mark in tokens) or tokens == list(ids))


@pytest.mark.parametrize("stream", (False, True))
def test_a_reply_that_cannot_be_decoded_rebuilds_the_session_and_the_next_one_works(stream: bool) -> None:
    class Engine(_Breakable):
        pass

    engine = Engine()
    _breakable(engine, ids=(ACT_SPEAK,))
    app, client = _ws_app(engine, stream_reply=stream)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.armed = 1
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        seen: list[dict] = []
        assert _until(ws, "session.recovered", seen)["during"] == "reply"
        assert "reply.done" not in [m["type"] for m in seen]
        assert app.state.runtime.limit_counts["recovery"] == 1 and not app.state.runtime.session.playing
        engine.generation.clear()
        engine.say("どうも。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(2))
        assert _until(ws, "reply.done")["text"] == "どうも。"


def test_a_session_start_that_cannot_be_decoded_still_answers_ready_and_is_reported() -> None:
    class Engine(_Breakable):
        pass

    engine = Engine()
    _breakable(engine, ch="指")
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.armed = 1
        ws.send_json({"type": "session.start", "system_text": "指示"})
        seen: list[dict] = []
        _until(ws, "session.ready", seen)
        assert [m for m in seen if m["type"] == "session.recovered"] == []
        assert app.state.runtime.limit_counts["recovery"] == 1 and app.state.runtime.session.system_text == "指示"


def test_a_playback_announcement_that_cannot_be_decoded_is_rejected_and_reported() -> None:
    class Engine(_Breakable):
        pass

    engine = Engine()
    _breakable(engine, ch="コ")
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.armed = 1
        ws.send_json({"type": "playback.started", "playback_id": "p1", "text": "コメントです", "userText": "コメント"})
        seen: list[dict] = []
        assert _until(ws, "playback.rejected", seen)["playback_id"] == "p1"
        assert [m["during"] for m in seen if m["type"] == "session.recovered"] == ["playback.started"]
        assert not app.state.runtime.session.playing and engine.violations == []


@pytest.mark.parametrize("by_yield", (False, True))
def test_a_stop_that_cannot_be_decoded_still_ends_the_playback_and_is_reported(by_yield: bool, tmp_path: Path) -> None:
    class Engine(_Breakable):
        pass

    engine = Engine()
    _breakable(engine, ch="ぬ")
    app, client = _ws_app(engine, log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        done = _until(ws, "reply.done")
        engine.armed = 1
        ws.send_json({"type": "playback.stopped", "playback_id": done.get("playback_id") or f"u{done['utterance_id']}", "spokenPrefix": "はぬ", "triggeredByYield": by_yield})
        seen: list[dict] = []
        assert _until(ws, "listening.resumed", seen)["carryover_tokens"] == 0
        assert [m["during"] for m in seen if m["type"] == "session.recovered"] == ["playback.stopped"]
        assert not app.state.runtime.session.playing and engine.violations == []
    resumed = [e for e in _json_events(tmp_path) if e["type"] == "listening.resumed"]
    assert resumed and resumed[-1]["speech_carried"] is False and resumed[-1]["carryover_tokens"] == 0


def test_what_was_heard_of_a_cut_off_reply_that_cannot_be_decoded_is_reported(wire) -> None:
    class Engine(_Breakable):
        pass

    engine = Engine()
    _breakable(engine, ch="ぬ")
    app, client = _ws_app(engine, stream_reply=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。今日はいい天気ですね。")
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_bytes(_step(2))
        cut = _until(ws, "yield")
        assert cut.get("playback_id")
        engine.armed = 1
        ws.send_json({"type": "playback.stopped", "playback_id": cut["playback_id"], "spokenPrefix": "こぬ"})
        seen: list[dict] = []
        _until(ws, "listening.resumed", seen)
        assert [m["during"] for m in seen if m["type"] == "session.recovered"] == ["playback.stopped"]


def test_a_connection_that_cannot_start_its_session_rebuilds_it_and_other_errors_pass_through() -> None:
    engine = _Failing()
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0))
    runtime.ensure_ready()

    class Odd(StrictKVEngine):
        armed = False

        def reset(self) -> None:
            if self.armed:
                raise KeyError("odd")
            super().reset()

    odd = Odd()
    other = DuplexRuntime(odd, session_cfg=SessionConfig(temperature=0.0))
    other.ensure_ready()
    odd.armed = True
    with pytest.raises(KeyError):
        other.take_over()
    with pytest.raises(KeyError):
        other.recover("test")


def test_a_judge_retry_that_fails_for_another_reason_is_raised_after_the_rebuild() -> None:
    class Engine(StrictKVEngine):
        phase = 0

        def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
            if self.phase and self.tokenize("コ")[0] in list(tokens):
                self.phase += 1
                raise RuntimeError("batch") if self.phase <= 3 else KeyError("odd")
            return super().decode_tokens(tokens, compute_last_logits=compute_last_logits)

    engine = Engine()
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(temperature=0.0))
    runtime.ensure_ready()
    engine.phase = 1  # the turn and its inner retry fail with a decode error, the retry after the rebuild does not
    with pytest.raises(KeyError):
        runtime.run_judge(JudgeRequest(user_text="コメント"))
    assert runtime.judge_recoveries == 1


# --------------------------------------------------------------------------- the rest of the socket
def test_the_recorder_after_close_and_with_failures_that_are_not_io_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import wave

    rec = SessionRecorder(tmp_path)
    with pytest.raises(AttributeError):  # only I/O and encoding errors are swallowed
        rec.event("session.start", conn=1, audio_constraints=5)
    monkeypatch.setattr(wave, "open", lambda *a, **k: (_ for _ in ()).throw(TypeError("not an I/O error")))
    with pytest.raises(TypeError):
        rec.mic(1, np.array([0.5], dtype=np.float32))
    monkeypatch.undo()
    rec.close()
    rec.event("reply.done", conn=1, utterance_id=1, text="遅い", stopped_reason="eog", interrupted=False, gen_ms=1)
    assert "遅い" not in (tmp_path / "conversation.md").read_text(encoding="utf-8")
    assert "遅い" not in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("path", ("history_overflow", "judge_overflow"))
def test_a_history_number_that_is_not_a_number_is_refused_not_a_crash(path: str) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    body = '{"user_text": "こんにちは", "history": [{"evt_id": 1e999}]}'
    with client:
        if path == "judge_overflow":
            res = client.post("/v1/judge", content=body, headers={"Content-Type": "application/json"})
            assert res.status_code == 400
        else:
            with client.websocket_connect("/v1/duplex") as ws:
                ws.send_text('{"history": [{"ai_action_id": 1e999}]}')
                assert _until(ws, "error")["message"].startswith("bad message")
                engine.decisions.append(ACT_LISTEN)
                ws.send_bytes(_step(1))
                assert _until(ws, "decision")["decision"] == ACT_LISTEN


def test_a_tts_address_that_is_not_an_address_fails_loudly() -> None:
    app, client = _ws_app(_ServerEngine(), tts_url="not-a-url")
    with client, pytest.raises(ValueError):
        client.post("/v1/tts", json={"text": "こんにちは"})


def test_a_message_that_only_mentions_a_metric_is_an_ordinary_message_during_a_reply(wire) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.extend([ACT_SPEAK, ACT_LISTEN])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 3)  # held until the messages below were read
        ws.send_bytes(_step(1))
        ws.send_bytes(_step(2))
        ws.send_json({"type": "playback.stopped", "playback_id": "stale", "client.metric": 1})
        ws.send_json({"type": "client.metric", "name": "x"})
        ws.send_bytes(_step(3))
        seen: list[dict] = []
        _until(ws, "reply.done", seen)
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert engine.violations == []


def test_a_stop_that_sends_a_truthy_snake_case_yield_flag_is_a_yield_stop() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        _until(ws, "reply.done")
        ws.send_json({"type": "playback.started", "playback_id": "x"})  # no text at all
        assert _until(ws, "playback.rejected")["playback_id"] == "x"
        ws.send_json({"type": "playback.stopped", "playback_id": "u1", "spoken_prefix": "はい。", "triggered_by_yield": True})
        assert _until(ws, "listening.resumed")["carryover_tokens"] >= 0
        assert not app.state.runtime.session.playing and app.state.runtime.session.speech_seen_in_span is True


def test_a_disconnect_with_audio_still_waiting_records_that_audio_and_stops_the_asr(wire, tmp_path: Path) -> None:
    released = threading.Event()

    def asr(pcm: np.ndarray) -> str:
        released.wait(5)
        return "遅い"

    engine = _ServerEngine()
    app, client = _ws_app(engine, asr_fn=asr, log_dir=tmp_path)
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。元気ですか。")
            engine.decisions.extend([ACT_SPEAK, ACT_LISTEN])
            engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 1)
            ws.send_bytes(_step(1))
            ws.send_json({"type": "playback.stopped", "playback_id": "stale"})  # holds later audio back
            ws.send_bytes(np.array([0.1, 0.2], dtype="<i2").tobytes() + b"\x01")
            ws.send_bytes(_step(2))
            _until(ws, "reply.done")
            _until(ws, "listening.resumed")
        released.set()
    events = _json_events(tmp_path)
    assert [e for e in events if e["type"] == "ws.close"]
    assert not any(e["type"] == "transcript.ready" for e in events)


# --------------------------------------------------------------------------- the ends of a connection


def _on_second_close_fail(monkeypatch: pytest.MonkeyPatch, error: Exception) -> list[int]:
    from starlette.websockets import WebSocket  # noqa: PLC0415

    original, calls = WebSocket.close, []

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        calls.append(code)
        if len(calls) == 1:
            raise error
        await original(self, code, reason)

    monkeypatch.setattr(WebSocket, "close", close)
    return calls


@pytest.mark.parametrize("error", (RuntimeError("closed already"),))
def test_an_older_socket_that_is_already_closed_is_dropped_without_a_failure(monkeypatch, error) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    calls = _on_second_close_fail(monkeypatch, error)
    with client, client.websocket_connect("/v1/duplex") as old:
        old.send_json({"type": "session.config", "system_text": ""})
        _until(old, "session.ready")
        with client.websocket_connect("/v1/duplex") as new:
            new.send_json({"type": "session.config", "system_text": ""})
            _until(new, "session.ready")
            old.send_bytes(_step(1))  # the older socket speaks and learns it was replaced
            engine.decisions.append(ACT_LISTEN)
            new.send_bytes(_step(2))
            assert _until(new, "decision")["decision"] == ACT_LISTEN
    assert len(calls) >= 1


def test_an_older_socket_whose_close_fails_for_another_reason_raises_that_failure(monkeypatch) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    _on_second_close_fail(monkeypatch, KeyError("odd"))
    with pytest.raises(KeyError):
        with client, client.websocket_connect("/v1/duplex") as old:
            old.send_json({"type": "session.config", "system_text": ""})
            _until(old, "session.ready")
            with client.websocket_connect("/v1/duplex") as new:
                new.send_json({"type": "session.config", "system_text": ""})
                _until(new, "session.ready")
                old.send_bytes(_step(1))
                old.receive()


def test_a_disconnect_during_a_reply_with_audio_waiting_is_recorded_and_ends_the_connection(wire, tmp_path: Path) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, log_dir=tmp_path)
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。元気ですか。")
            engine.decisions.append(ACT_SPEAK)
            engine.hold = lambda: wire.wait(lambda: wire.disconnected)
            ws.send_bytes(_step(1))
            ws.send_json({"type": "playback.stopped", "playback_id": "stale"})  # a control message holds audio back
            ws.send_bytes(_step(2))
            ws.send_bytes(b"\x01")  # not even one sample, and a metric
            ws.send_json({"type": "client.metric", "name": "late"})
            ws.close()
        with client.websocket_connect("/v1/duplex") as again:
            engine.decisions.append(ACT_LISTEN)
            again.send_bytes(_step(3))
            assert _until(again, "decision")["decision"] == ACT_LISTEN
    events = _json_events(tmp_path)
    assert [e["type"] for e in events].count("ws.close") == 2
    assert (tmp_path / "mic_conn1.wav").stat().st_size > 44 + 2 * 2 * FRAMES_PER_STEP
    assert engine.violations == []


def test_an_empty_piece_of_audio_during_a_reply_is_heard_as_nothing_and_not_recorded(wire, tmp_path: Path) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.extend([ACT_SPEAK, ACT_LISTEN])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 3)
        ws.send_bytes(_step(1))
        ws.send_bytes(b"\x01")
        ws.send_bytes(_step(2))
        _until(ws, "reply.done")
    assert engine.violations == [] and (tmp_path / "mic_conn1.wav").stat().st_size > 44


def test_an_unexpected_failure_still_records_the_end_of_the_connection_and_stops_the_asr(wire, tmp_path: Path, monkeypatch) -> None:
    from starlette.websockets import WebSocket  # noqa: PLC0415

    released = threading.Event()

    def asr(pcm: np.ndarray) -> str:
        released.wait(5)
        return "遅い"

    original = WebSocket.send_text

    async def send_text(self, data: str) -> None:
        if '"reply.done"' in data:
            raise KeyError("odd")
        await original(self, data)

    engine = _ServerEngine()
    app, client = _ws_app(engine, asr_fn=asr, log_dir=tmp_path)
    monkeypatch.setattr(WebSocket, "send_text", send_text)
    with pytest.raises(KeyError):
        with client, client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。元気ですか。")
            engine.decisions.append(ACT_SPEAK)
            engine.hold = lambda: wire.wait(lambda: wire.audio_delivered >= 2 and wire.audio_handled >= 2)
            ws.send_bytes(_step(1))
            ws.send_json({"type": "playback.stopped", "playback_id": "stale"})
            ws.send_bytes(_step(2))
            _until(ws, "reply.done")
    released.set()
    kinds = [e["type"] for e in _json_events(tmp_path)]
    assert kinds.count("ws.close") == 1
    assert (tmp_path / "mic_conn1.wav").stat().st_size > 44


def _failing_sends(monkeypatch, marker: str, error: Exception, after: int = 0) -> list[str]:
    from starlette.websockets import WebSocket  # noqa: PLC0415

    original, seen = WebSocket.send_text, []

    async def send_text(self, data: str) -> None:
        if marker in data:
            seen.append(data)
            if len(seen) > after:
                raise error
        await original(self, data)

    monkeypatch.setattr(WebSocket, "send_text", send_text)
    return seen


def test_a_streamed_reply_goes_on_when_the_client_stops_taking_its_pieces(monkeypatch) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, stream_reply=True)
    attempts = _failing_sends(monkeypatch, '"reply.delta"', RuntimeError("closed"), after=1)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        done = _until(ws, "reply.done")
        assert done["text"] == "こんにちは。元気ですか。" and engine.violations == []
        assert len(attempts) == 2  # one taken, one refused, and no more tries on a client that is gone


def test_a_streamed_reply_that_fails_for_another_reason_is_not_swallowed(monkeypatch) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, stream_reply=True)
    _failing_sends(monkeypatch, '"reply.delta"', KeyError("odd"))
    with pytest.raises(KeyError):
        with client, client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。")
            engine.decisions.append(ACT_SPEAK)
            ws.send_bytes(_step(1))
            _until(ws, "reply.done")


@pytest.mark.parametrize("stream", (False, True))
def test_a_client_that_is_gone_when_the_reply_is_sent_ends_the_connection_and_its_asr_cleanly(wire, tmp_path: Path, monkeypatch, stream: bool) -> None:
    from starlette.websockets import WebSocketDisconnect  # noqa: PLC0415

    released = threading.Event()

    def asr(pcm: np.ndarray) -> str:
        released.wait(5)
        return "遅い"

    engine = _ServerEngine()
    app, client = _ws_app(engine, asr_fn=asr, log_dir=tmp_path, stream_reply=stream)
    _failing_sends(monkeypatch, '"reply.done"', WebSocketDisconnect(1006))
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。元気ですか。")
            engine.decisions.append(ACT_SPEAK)
            engine.hold = lambda: wire.wait(lambda: wire.audio_delivered >= 2 and wire.audio_handled >= 2)
            ws.send_bytes(_step(1))
            ws.send_json({"type": "playback.stopped", "playback_id": "stale"})
            ws.send_bytes(_step(2))
            deadline = time.monotonic() + 10
            while "ws.close" not in (tmp_path / "events.jsonl").read_text(encoding="utf-8"):  # the server ended the connection
                assert time.monotonic() < deadline
                time.sleep(0.01)
        released.set()
    kinds = [e["type"] for e in _json_events(tmp_path)]
    assert kinds.count("ws.close") == 1
    assert (tmp_path / "mic_conn1.wav").stat().st_size > 44


def test_a_playback_announced_without_an_id_is_accepted_with_an_empty_id() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        ws.send_json({"type": "playback.started", "text": "コメントです"})
        assert _until(ws, "playback.accepted")["playback_id"] == ""
        assert app.state.runtime.session.playing
        ws.send_json({"type": "playback.stopped", "playback_id": ""})
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert not app.state.runtime.session.playing


def test_what_was_heard_of_a_cut_off_reply_may_be_left_out(wire) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, stream_reply=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。今日はいい天気ですね。")
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_bytes(_step(2))
        cut = _until(ws, "yield")
        session = app.state.runtime.session
        assert not session.playing and session.speech_seen_in_span  # the interruption is already being heard
        ws.send_json({"type": "playback.stopped", "playback_id": cut["playback_id"]})
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 0
        assert engine.violations == []


def test_a_failure_nobody_expects_in_a_streamed_reply_still_ends_the_pieces_and_the_record(tmp_path: Path) -> None:
    def boom() -> None:
        raise KeyError("odd")

    engine = _ServerEngine()
    app, client = _ws_app(engine, stream_reply=True, log_dir=tmp_path)
    with pytest.raises(KeyError):
        with client, client.websocket_connect("/v1/duplex") as ws:
            engine.say("こんにちは。")
            engine.decisions.append(ACT_SPEAK)
            engine.hold = boom
            ws.send_bytes(_step(1))
            ws.receive_json()
    assert [e["type"] for e in _json_events(tmp_path)].count("ws.close") == 1


def test_a_playback_is_not_started_over_speech_the_user_is_still_making() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, session_cfg=SessionConfig(temperature=0.0, speech_onset_confirm_ticks=1))
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        _until(ws, "decision")
        assert app.state.runtime.session.speech_seen_in_span
        ws.send_json({"type": "playback.started", "playback_id": "p1", "text": "コメントです"})
        assert _until(ws, "playback.rejected")["playback_id"] == "p1"
        assert not app.state.runtime.session.playing and engine.violations == []


def test_a_second_interruption_in_the_next_reply_is_reported_again(tmp_path: Path) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for n in range(2):
            engine.say("はい。")
            engine.decisions.append(ACT_SPEAK)
            ws.send_bytes(_step(1 + 4 * n))
            done = _until(ws, "reply.done")
            engine.decisions.append(ACT_YIELD)
            ws.send_bytes(_step(2 + 4 * n))
            assert _until(ws, "yield")["reason"] == "playing_barge_in"
            ws.send_json({"type": "playback.stopped", "playback_id": f"u{done['utterance_id']}", "triggeredByYield": True})
            _until(ws, "listening.resumed")
        assert engine.violations == []
    resumed = [e for e in _json_events(tmp_path) if e["type"] == "listening.resumed"]
    assert [e["speech_carried"] for e in resumed] == [True, True]  # the interruption was speech and it is kept
    stops = [e for e in _json_events(tmp_path) if e["type"] == "playback.stopped"]
    assert [e["triggeredByYield"] for e in stops] == [True, True]


def test_the_first_tick_after_a_reply_was_cut_off_does_not_weigh_silence(wire, monkeypatch) -> None:
    from tofu_duplex.session import DuplexSession  # noqa: PLC0415

    results: list = []
    original = DuplexSession.step_audio

    def recording(self, *args, **kwargs):
        res = original(self, *args, **kwargs)
        results.append(res)
        return res

    monkeypatch.setattr(DuplexSession, "step_audio", recording)
    engine = _ServerEngine()
    app, client = _ws_app(engine, stream_reply=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。今日はいい天気ですね。")
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD])
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step(1))
        ws.send_bytes(_step(2))
        _until(ws, "yield")
        engine.decisions.append(ACT_IDLE)
        ws.send_bytes(_step(3))
        _until(ws, "decision")
    assert ACT_IDLE not in results[-1].logits_summary and engine.violations == []


def test_one_sample_at_a_time_still_adds_up_to_a_step() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    raw = _step(1)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(raw[:2])  # a single 16-bit sample
        ws.send_bytes(raw[2:])
        assert _until(ws, "decision")["decision"] == ACT_LISTEN
        assert engine.violations == []


def test_what_is_sent_is_readable_text_and_what_is_recorded_keeps_every_field_but_the_type(tmp_path: Path) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine, log_dir=tmp_path, stream_reply=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        raw = ""
        while '"reply.done"' not in raw:
            raw = ws.receive_text()
            assert "\\u" not in raw  # Japanese goes over the wire as it is
        done = json.loads(raw)
        ws.send_json({"type": "playback.stopped", "playback_id": f"u{done['utterance_id']}", "spokenPrefix": "こんにちは", "triggeredByYield": False})
        _until(ws, "listening.resumed")
    events = _json_events(tmp_path)
    clauses = [e for e in events if e["type"] == "clause"]
    assert [c["text"] for c in clauses] == ["こんにちは。", "元気ですか。"] and all(c["utterance_id"] == done["utterance_id"] for c in clauses)
    stop = next(e for e in events if e["type"] == "playback.stopped")
    assert stop["spokenPrefix"] == "こんにちは" and stop["triggeredByYield"] is False


# --------------------------------------------------------------------------- unexpected errors stay visible
def test_an_unexpected_error_while_reading_a_judge_request_is_not_taken_for_a_bad_request(monkeypatch) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    monkeypatch.setattr(srv, "_parse_history", lambda raw: (_ for _ in ()).throw(RuntimeError("bug in the parser")))
    with client, pytest.raises(RuntimeError, match="bug in the parser"):
        client.post("/v1/judge", json={"user_text": "こんにちは"})


def test_an_unexpected_error_while_reading_a_websocket_message_is_not_taken_for_a_bad_message(monkeypatch) -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    monkeypatch.setattr(srv, "_parse_history", lambda raw: (_ for _ in ()).throw(RuntimeError("bug in the parser")))
    seen: list[dict] = []
    with pytest.raises(RuntimeError, match="bug in the parser"):
        with client, client.websocket_connect("/v1/duplex") as ws:
            ws.send_text(json.dumps({"type": "client.metric"}))
            for _ in range(5):
                seen.append(ws.receive_json())
    assert not any(m.get("type") == "error" and str(m.get("message", "")).startswith("bad message") for m in seen)


def test_a_message_nested_too_deeply_gets_an_error_and_the_connection_goes_on() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        ws.send_text("[" * 200000)
        assert _until(ws, "error")["message"].startswith("bad message")
        engine.decisions.append(ACT_LISTEN)
        ws.send_bytes(_step(1))
        assert _until(ws, "decision")["decision"] == ACT_LISTEN


# --------------------------------------------------------------------------- mutation survivors (seed 4)
def test_during_a_playback_only_a_yield_decision_asks_the_client_to_stop() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        done = _until(ws, "reply.done")
        seen: list[dict] = []
        for n, act in enumerate((ACT_LISTEN, ACT_IDLE, ACT_LISTEN, ACT_YIELD), start=2):
            engine.decisions.append(act)
            ws.send_bytes(_step(n))
            assert _until(ws, "decision", seen)["decision"] == act
        assert app.state.runtime.session.playing
        # Why stop the wait on a message that must come: a missing `yield` would block the read for good.
        ws.send_json({"type": "playback.stopped", "playback_id": f"u{done['utterance_id']}", "triggeredByYield": True})
        _until(ws, "listening.resumed", seen)
        assert [m["type"] for m in seen] == ["decision"] * 4 + ["yield", "listening.resumed"]  # the yield follows the yield decision only
        assert next(m for m in seen if m["type"] == "yield")["reason"] == "playing_barge_in" and engine.violations == []


def test_a_playback_the_client_announces_can_be_cut_in_on() -> None:
    engine = _ServerEngine()
    app, client = _ws_app(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        ws.send_json({"type": "playback.started", "playback_id": "p0", "text": "コメントです"})
        assert _until(ws, "playback.accepted")["playback_id"] == "p0"
        engine.decisions.append(ACT_YIELD)
        ws.send_bytes(_step(1))
        seen: list[dict] = []
        _until(ws, "decision", seen)
        ws.send_json({"type": "playback.stopped", "playback_id": "p0", "triggeredByYield": True})
        _until(ws, "listening.resumed", seen)  # a missing `yield` must not block the read for good
        cut = next(m for m in seen if m["type"] == "yield")
        assert cut["reason"] == "playing_barge_in" and cut["playback_id"] == "p0" and engine.violations == []


@pytest.mark.parametrize("replace_history", (False, True))
def test_the_transcript_of_an_utterance_whose_reply_could_not_be_written_is_not_a_replacement(replace_history: bool) -> None:
    class Engine(_Breakable):
        pass

    engine = Engine()
    _breakable(engine, ids=(ACT_SPEAK,))
    app, client = _ws_app(engine, asr_fn=lambda pcm: "遅い", replace_history_with_asr=replace_history)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.armed = 1
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        seen: list[dict] = []
        assert _until(ws, "session.recovered", seen)["during"] == "reply"
        done = _until(ws, "transcript.ready", seen)
        assert done["text"] == "遅い" and done["replaced"] is False


def test_a_server_without_a_speech_recognizer_starts_no_recognition_for_an_utterance(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio  # noqa: PLC0415

    started: list[str] = []
    original = asyncio.create_task

    def spy(coro, *args, **kwargs):
        if getattr(coro, "__qualname__", "").endswith("_run_async_asr"):
            started.append(coro.__qualname__)
        return original(coro, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", spy)
    engine = _ServerEngine()
    app, client = _ws_app(engine)  # no asr_fn
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        _until(ws, "reply.done")
        assert started == [] and engine.violations == []
    # and the same wiring does start one when a recognizer is given
    engine = _ServerEngine()
    app, client = _ws_app(engine, asr_fn=lambda pcm: "こんにちは")
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("はい。")
        engine.decisions.append(ACT_SPEAK)
        ws.send_bytes(_step(1))
        _until(ws, "transcript.ready")
    assert len(started) == 1
