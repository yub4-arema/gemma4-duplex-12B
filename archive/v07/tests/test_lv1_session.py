"""Unit tests for Lv1DuplexSessionManager, auto summary+KV reset, and FastAPI lv1 backend."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np

from tofu_llm.demo.lv1_session import Lv1DuplexSessionManager
from tofu_llm.demo.server import create_app


class FakeLv1Engine:
    """In-memory fake of Lv1StreamingEngine for deterministic unit tests."""

    def __init__(self, script: list[str], n_ctx: int = 8192) -> None:
        self.cfg = SimpleNamespace(model_path="fake.gguf", n_ctx=n_ctx)
        self.media_marker = "<__media__>"
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._script = list(script)
        self.decoded_texts: list[str] = []
        self.rollbacks: list[int] = []
        self.reset_count = 0

    def reset(self) -> None:
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self.reset_count += 1

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        self.rollbacks.append(pos)
        self.cur_pos = pos

    def decode_text(
        self, text: str, add_special: bool = False, parse_special: bool = True, compute_last_logits: bool = False
    ) -> int:
        self.decoded_texts.append(text)
        n = max(1, len(text) // 8)
        self.cur_pos += n
        return n

    def begin_audio_span(self, prefix_text: str) -> int:
        self.in_audio_span = True
        self.audio_span_tokens = 0
        return self.decode_text(prefix_text)

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int:
        n = max(1, int(pcm_f32.size // 640))
        self.cur_pos += n
        self.audio_span_tokens += n
        return n

    def end_audio_span(self, suffix_text: str = "", compute_last_logits: bool = True) -> int:
        self.in_audio_span = False
        return self.decode_text(suffix_text)

    def speculative_probe(self, suffix_text: str, max_new_tokens: int = 48, **kwargs):
        cp = self.cur_pos
        self.cur_pos += 10
        raw = self._script.pop(0)
        return [1, 2, 3], raw, cp

    def rollback_to_audio_span(self, pos: int) -> None:
        self.rollbacks.append(pos)
        self.cur_pos = pos
        self.in_audio_span = True

    def reset_audio_span_with_lookback(self, span_start_pos: int, prefix_text: str, lookback_pcm=None) -> int:
        self.rollback(span_start_pos)
        self.in_audio_span = False
        n = self.begin_audio_span(prefix_text)
        if lookback_pcm is not None and len(lookback_pcm) >= 640:
            n += self.push_audio_pcm(lookback_pcm, flush_pad=False)
        return n

    def rewind_and_recommit_turn(self, turn_start_pos: int, replacement_text: str) -> int:
        self.rollback(turn_start_pos)
        self.in_audio_span = False
        return self.decode_text(replacement_text)

    def generate_stream(self, max_new_tokens: int = 192, **kwargs):
        raw = self._script.pop(0)
        for i, ch in enumerate(raw):
            self.cur_pos += 1
            yield i + 100, ch


def _pcm16_b64(duration_s: float = 0.2) -> str:
    samples = np.zeros(int(16000 * duration_s), dtype=np.int16)
    return base64.b64encode(samples.tobytes()).decode("ascii")


def test_lv1_stream_probe_rollback_and_silence_followup() -> None:
    engine = FakeLv1Engine(
        script=[
            "まだ話の途中\n<channel|><unused8>",  # mid-probe -> listen -> rollback
            "末尾もlisten\n<channel|><unused8>",  # end of VOICE_SPEAKING -> listen
            "<channel|><unused6><unused10>motion:smile<unused11>こんにちは！",  # EVT_SILENCE -> speak
        ]
    )
    mgr = Lv1DuplexSessionManager(engine=engine)
    mgr.config.tts_backend = "off"
    mgr.config.auto_summary_reset = False
    events: list[dict] = []

    async def emit(msg: dict) -> None:
        events.append(msg)

    async def run() -> None:
        await mgr.start_audio_stream(emit=emit, status="speaking")
        ack = await mgr.push_audio_chunk(_pcm16_b64(0.2))
        assert ack["audio_tokens"] == 5
        probe = await mgr.probe_audio_stream(emit=emit)
        assert probe["action"] == "listen"
        assert probe["rolled_back"] is True
        assert len(engine.rollbacks) == 1
        await mgr.push_audio_chunk(_pcm16_b64(0.2))
        act = await mgr.end_audio_stream(emit=emit, auto_silence_followup=True)
        assert act is not None
        assert act.action == "speak"
        assert act.plain_text == "こんにちは！"

    asyncio.run(run())
    mgr.close()
    assert any(e["type"] == "probe_result" and e["rolled_back"] for e in events)
    assert any(e["type"] == "turn_end" and e["action"] == "speak" for e in events)


def test_lv1_auto_summary_reset_preserves_memory() -> None:
    engine = FakeLv1Engine(
        script=[
            "<channel|><unused6><unused10>motion:smile<unused11>イチゴいいですね！",
            "- ユーザーはイチゴを2パック買った\n- 食べ方を相談中",
        ]
    )
    mgr = Lv1DuplexSessionManager(engine=engine)
    mgr.config.tts_backend = "off"
    mgr.config.auto_summary_reset = True
    mgr.config.summary_reset_threshold = 1  # trigger after 1 audio turn
    events: list[dict] = []

    async def emit(msg: dict) -> None:
        events.append(msg)

    async def run() -> None:
        await mgr.start_audio_stream(emit=emit, status="complete")
        await mgr.push_audio_chunk(_pcm16_b64(0.4))
        await mgr.end_audio_stream(emit=emit)

    asyncio.run(run())
    mgr.close()
    assert engine.reset_count == 1
    assert "イチゴを2パック" in mgr.conversation_summary
    assert any(e["type"] == "summary_reset" for e in events)
    assert any("イチゴを2パック" in t for t in engine.decoded_texts)


def test_server_lv1_health_and_ws_stream(tmp_path) -> None:
    engine = FakeLv1Engine(
        script=[
            "聞き続けよう\n<channel|><unused8>",
            "<channel|><unused6><unused10>motion:smile<unused11>了解しました！",
        ]
    )
    app = create_app(backend="lv1", lv1_engine=engine, project_root=tmp_path)
    client = TestClient(app)

    h = client.get("/api/health").json()
    assert h["ok"] is True
    assert h["backend"] == "lv1"

    with client.websocket_connect("/ws/duplex") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["backend"] == "lv1"

        ws.send_json({"type": "configure", "tts_backend": "off"})
        cfg = ws.receive_json()
        assert cfg["type"] == "configured"

        ws.send_json({"type": "audio_stream_start", "status": "complete"})
        started = ws.receive_json()
        assert started["type"] == "audio_stream_started"

        ws.send_json({"type": "audio_chunk", "pcm_b64": _pcm16_b64(0.2)})
        ack = ws.receive_json()
        assert ack["type"] == "audio_chunk_ack"

        ws.send_json({"type": "audio_probe"})
        probe = ws.receive_json()
        assert probe["type"] == "probe_result"
        assert probe["rolled_back"] is True

        ws.send_json({"type": "audio_stream_end"})
        saw_turn_end = False
        for _ in range(40):
            ev = ws.receive_json()
            if ev["type"] == "turn_end":
                assert ev["action"] == "speak"
                assert ev["plain_text"] == "了解しました！"
                saw_turn_end = True
                break
        assert saw_turn_end


def test_sentence_cutter_tofulive_rules() -> None:
    from tofu_llm.demo.session import SentenceCutter

    cutter = SentenceCutter()
    # Early comma before index 11 does NOT cut
    assert cutter.push("えっと、") == []
    # Reaching comma at index >= 11 cuts the first clause early
    out1 = cutter.push("まず最初に言いたいことは、")
    assert out1 == ["えっと、まず最初に言いたいことは、"]
    # Second clause ignores commas and cuts on sentence-ending punctuation (keeping compound !?)
    assert cutter.push("すごく楽しくて、本当に最高でした！？") == ["すごく楽しくて、本当に最高でした！？"]
    assert cutter.push("次の文") == []
    assert cutter.flush() == ["次の文"]


def test_lv1_streaming_clause_tts(monkeypatch) -> None:
    from tofu_llm.demo import lv1_session as lv1_mod

    synthesized: list[tuple[str, float, int | None]] = []

    async def fake_synth(
        text: str,
        tags: list[str],
        backend: str,
        irodori_url: str,
        edge_voice: str = "",
        speed: float = 1.0,
        seed: int | None = 1,
    ):
        synthesized.append((text, speed, seed))
        return b"RIFFFAKEWAV"

    monkeypatch.setattr(lv1_mod, "synthesize_tts_wav", fake_synth)

    engine = FakeLv1Engine(
        script=[
            "答える\n<channel|><unused6><unused10>motion:smile<unused11>わたしがこの大学を志望した理由は、AIの研究がしたかったからです。ぜひよろしくお願いします！"
        ]
    )
    mgr = Lv1DuplexSessionManager(engine=engine, irodori_url="http://127.0.0.1:18090")
    mgr.config.tts_backend = "speechcpp"
    mgr.config.tts_speed = 1.0
    mgr.config.tts_seed = 1
    mgr.config.stream_tts_clauses = True
    mgr.config.auto_summary_reset = False

    events: list[dict] = []

    async def emit(msg: dict) -> None:
        events.append(msg)

    async def run() -> None:
        await mgr.start_audio_stream(emit=emit, status="complete")
        await mgr.push_audio_chunk(_pcm16_b64(0.4))
        await mgr.end_audio_stream(emit=emit)

    asyncio.run(run())
    mgr.close()

    tts_events = [e for e in events if e["type"] == "tts_audio"]
    assert [e["text"] for e in tts_events] == [
        "わたしがこの大学を志望した理由は、",
        "AIの研究がしたかったからです。",
        "ぜひよろしくお願いします！",
    ]
    assert all(e["is_streaming_clause"] is True for e in tts_events)
    assert all(spd == 1.0 and sd == 1 for _, spd, sd in synthesized)
