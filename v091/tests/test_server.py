"""server.py と session.py を合わせた結合の不変条件（偽エンジン、WebSocket 経由）。

守ること:
- 判断はヘッドの出力だけ。サーバが足すのは ResourceLimits の「聞き取り 45 秒」だけ（例外）。
- 音量・無音・経過時間だけを変えても、ヘッドの出力が同じなら decision は同じ。
- 上限で SPEAK / IDLE を強制しても、聞いた話は捨てない（P0-4）、KV は壊れない。
- 旧 ListeningGuard のような、判断を上書きする層が無い。
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from _fakes import AUDIO_KINDS, STEP, FakeEngine, pcm
from tofu_duplex import server as srv
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD
from tofu_duplex.session import SessionConfig

SRC = Path(__file__).resolve().parents[1] / "src" / "tofu_duplex"
NAMES = {ACT_IDLE: "ACT_IDLE", ACT_LISTEN: "ACT_LISTEN", ACT_SPEAK: "ACT_SPEAK", ACT_YIELD: "ACT_YIELD"}


def to_bytes(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


class Client:
    def __init__(self, heads, limits=None, reply="はい、わかりました。", cfg=None):
        self.engine = FakeEngine(heads=heads, reply=reply)
        self.app = srv.create_app(self.engine, session_cfg=cfg, limits=limits, tts_url=None)
        self.runtime = self.app.state.runtime

    def __enter__(self):
        self._tc = TestClient(self.app)
        self._tc.__enter__()
        self.ws = self._tc.websocket_connect("/v1/duplex")
        self.ws.__enter__()
        self.ws.send_json({"type": "session.start"})
        assert self.ws.receive_json()["type"] == "session.ready"
        return self

    def __exit__(self, *a):
        self.ws.__exit__(*a)
        self._tc.__exit__(*a)

    def step(self, kind="tone", i=0):
        """1 tick 流し、decision とその後の返答メッセージ一式を返す。"""
        self.ws.send_bytes(to_bytes(pcm(kind, seed=i)))
        msgs = []
        while True:
            m = self.ws.receive_json()
            msgs.append(m)
            if m["type"] == "decision":
                break
        dec = msgs[-1]
        if dec["decision"] == ACT_SPEAK:
            while True:
                m = self.ws.receive_json()
                msgs.append(m)
                if m["type"] in ("reply.done", "yield"):
                    break
        return dec, msgs


# ---------------------------------------------------------------- 聞き取り 45 秒（唯一の例外）
def test_limits_hold_only_resource_limits():
    assert {f.name for f in dataclasses.fields(srv.ResourceLimits)} == {"max_listen_seconds", "recovery_history_turns"}
    assert srv.ResourceLimits().max_listen_seconds == 45.0


def test_listen_cap_forces_speak_at_45s_only_after_speech():
    with Client([ACT_LISTEN] * 300) as c:
        first = None
        for i in range(300):
            dec, msgs = c.step("silence", i)
            if "limit" in dec:
                first = i
                break
            assert dec["decision"] == ACT_LISTEN
        assert first is not None
        # 45 秒ぶんを聞いたあと（直前の tick までで 45 秒以上）に、一度だけ強制する。
        assert 45.0 <= first * 0.24 <= 45.5, first * 0.24
        assert dec["limit"] == "span_cap" and dec["decision"] == ACT_SPEAK and dec["raw_decision"] == ACT_LISTEN
        assert any(m["type"] == "reply.done" for m in msgs)
        assert dict(c.runtime.guard_counts) == {"span_cap": 1}


def test_listen_cap_drops_when_no_speech_was_heard():
    # ヘッドが IDLE なら話は無い。span は短いまま、上限に届かない（誤って話し始めない）。
    with Client([ACT_IDLE] * 400) as c:
        for i in range(400):
            dec, _ = c.step("loud", i)
            assert "limit" not in dec and dec["decision"] == ACT_IDLE and dec["dropped_idle"]
        assert not c.runtime.guard_counts


def test_cap_zero_disables_the_limit():
    with Client([ACT_LISTEN] * 260, limits=srv.ResourceLimits(max_listen_seconds=0)) as c:
        for i in range(260):
            dec, _ = c.step("tone", i)
            assert "limit" not in dec and dec["decision"] == ACT_LISTEN


def test_cap_just_below_limit_does_not_fire():
    with Client([ACT_LISTEN] * 180) as c:  # 43.2 秒
        for i in range(180):
            dec, _ = c.step("tone", i)
            assert "limit" not in dec


def test_long_silence_without_heads_never_speaks():
    # 5 分の無音。ヘッドが何も言わない（IDLE）なら、時間が経っても話さず、上限も働かない。
    with Client([]) as c:
        for i in range(1250):
            dec, _ = c.step("silence", i)
            assert dec["decision"] == ACT_IDLE and "limit" not in dec


# ---------------------------------------------------------------- 音声に依存しない
@pytest.mark.parametrize("heads", [
    [ACT_IDLE, ACT_LISTEN, ACT_LISTEN, ACT_IDLE, ACT_SPEAK],
    [ACT_LISTEN, ACT_SPEAK],
    [ACT_IDLE, ACT_SPEAK],
])
def test_decisions_over_websocket_do_not_depend_on_audio(heads):
    results = {}
    for kind in AUDIO_KINDS:
        with Client(list(heads)) as c:
            seq = []
            for i in range(len(heads)):
                dec, _ = c.step(kind, i)
                seq.append((dec["decision"], dec["raw_decision"], dec["dropped_idle"], dec.get("limit")))
            results[kind] = seq
    assert all(r == results["silence"] for r in results.values()), results


def test_p04_through_server_idle_after_speech_keeps_listening():
    with Client([ACT_LISTEN] + [ACT_IDLE] * 10) as c:
        for i in range(11):
            dec, _ = c.step("silence", i)
            assert dec["decision"] == ACT_LISTEN and not dec["dropped_idle"]
        assert c.runtime.session.listening_pcm().size == 11 * STEP


def test_confirm_ticks_hold_through_server():
    cfg = SessionConfig(speak_confirm_ticks=3)
    with Client([ACT_SPEAK, ACT_SPEAK, ACT_LISTEN, ACT_SPEAK, ACT_SPEAK, ACT_SPEAK], cfg=cfg) as c:
        got = [c.step("loud", i)[0]["decision"] for i in range(6)]
    assert got == [ACT_LISTEN] * 5 + [ACT_SPEAK]


def test_yield_flow_and_carryover_over_websocket():
    with Client([ACT_SPEAK, ACT_YIELD]) as c:
        dec, msgs = c.step("tone", 0)
        assert dec["decision"] == ACT_SPEAK
        assert [m["text"] for m in msgs if m["type"] == "reply.done"] == ["はい、わかりました。"]
        assert c.runtime.session.playing
        dec, msgs = c.step("tone", 1)
        assert dec["decision"] == ACT_YIELD
        y = c.ws.receive_json()
        assert y["type"] == "yield" and y["reason"] == "playing_barge_in"
        c.ws.send_json({"type": "playback.stopped", "playback_id": y["playback_id"],
                        "spokenPrefix": "はい、", "triggeredByYield": True})
        r = c.ws.receive_json()
        assert r["type"] == "listening.resumed"
        sess = c.runtime.session
        assert not sess.playing and sess.speech_seen_in_span
        assert len(sess.trace_tokens()) == c.engine.cur_pos
        # 割り込みの話を IDLE で捨てない。
        dec, _ = c.step("silence", 2)
        assert not dec["dropped_idle"]


# ---------------------------------------------------------------- 静的な確認
def _names(path: Path) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(n.name)
        elif isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out


def test_no_decision_overriding_layer_remains():
    names = {n.lower() for n in _names(SRC / "server.py")}
    assert not {n for n in names if "listeningguard" in n or n in {"vad", "rms", "silence_ms", "energy"}}
    assert "listeningguard" not in {n.lower() for n in _names(SRC / "session.py")}


def test_server_does_not_measure_loudness():
    used = _names(SRC / "server.py")
    assert not used & {"active_rms", "normalize_rms", "find_speech_bounds", "trim_to_speech", "digital_zero_ratio"}


def test_force_decision_is_only_the_span_cap():
    """step_audio の force_decision に渡すのは、span 上限のときの値だけ。"""
    tree = ast.parse((SRC / "server.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and any(k.arg == "force_decision" for k in n.keywords)]
    assert len(calls) == 1
    src = (SRC / "server.py").read_text(encoding="utf-8")
    assert src.count("force_decision") == 1


def _args(**kw):
    ns = argparse.Namespace(onset_confirm=None, speak_confirm=None, yield_confirm=None, listening_bias=None,
                            playing_bias=None, quarantine_escape=None, quarantine_repeat=None,
                            cross_turn_repeat_penalty=None, presence_penalty=None, max_audio_history_turns=None)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_build_session_config_cli_overrides_only_what_is_given():
    base = SessionConfig()
    cfg = srv.build_session_config(_args())
    assert cfg == base
    cfg = srv.build_session_config(_args(speak_confirm=3, yield_confirm=2, onset_confirm=4))
    assert (cfg.speak_confirm_ticks, cfg.yield_confirm_ticks, cfg.speech_onset_confirm_ticks) == (3, 2, 4)
    assert srv.build_session_config(_args(), serving=True).max_audio_history_turns == 3


def test_sentence_cutter_cuts_on_sentence_ends_and_flushes_rest():
    cutter = srv.SentenceCutter()
    out = []
    for piece in ["こんにちは", "。今日は", "いい天気ですね。", "ええ"]:
        out += cutter.push(piece)
    out += cutter.flush()
    assert "".join(out) == "こんにちは。今日はいい天気ですね。ええ"
    assert cutter.flush() == []


def test_decode_pcm_bytes_formats():
    i16 = np.array([0, 16384, -32768], dtype="<i2")
    assert np.allclose(srv._decode_pcm_bytes(i16.tobytes(), "int16"), [0, 0.5, -1.0])
    f32 = np.array([0.25, -0.5], dtype="<f4")
    assert np.allclose(srv._decode_pcm_bytes(f32.tobytes(), "float32"), [0.25, -0.5])
    assert srv._decode_pcm_bytes(b"", "int16").size == 0
    assert srv._decode_pcm_bytes(i16.tobytes() + b"\x01", "int16").size == 3  # 端数は捨てる


def test_health_reports_guard_counts():
    with Client([]) as c:
        h = c._tc.get("/health").json()
        assert h["ready"] and h["guard_counts"] == {} and h["mode"] == "control_token"
