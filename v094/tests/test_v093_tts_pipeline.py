"""Stdlib-unittest checks for the backend-neutral v0.9.3 TTS pipeline."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import sys
import threading
import time
import unittest
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from tofu_duplex.tts_pipeline import (
    FirstClauseGpuGate,
    IrodoriTtsBackend,
    OpenAICompatTtsBackend,
    TtsPipeline,
    TtsSynthRequest,
    VoicevoxTtsBackend,
    create_tts_backend,
)


def _pcm16_bytes(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2").tobytes()


def _wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(_pcm16_bytes(samples))
    return buf.getvalue()


def _read_wav_mono(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, sr


def _request(text: str, **kwargs: object) -> TtsSynthRequest:
    return TtsSynthRequest(text=text, spoken_text=text, **kwargs)


class _MockTtsHttpServer:
    def __init__(self, responder=None) -> None:
        self.requests: list[dict[str, object]] = []
        self.lock = threading.Lock()
        self._drop_next = False
        self.responder = responder or (lambda item: (200, b"wav", "audio/wav"))
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                parsed = urllib.parse.urlsplit(self.path)
                query_multi = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                query = {key: values[0] if len(values) == 1 else values for key, values in query_multi.items()}
                try:
                    body_json = json.loads(raw.decode("utf-8")) if raw else None
                except (UnicodeDecodeError, json.JSONDecodeError):
                    body_json = None
                item = {
                    "path": parsed.path,
                    "query": query,
                    "raw_body": raw,
                    "json": body_json,
                }
                with outer.lock:
                    outer.requests.append(item)
                    drop = outer._drop_next
                    if drop:
                        outer._drop_next = False
                if drop:
                    self.close_connection = True
                    return
                try:
                    status, body, content_type = outer.responder(item)
                except Exception as exc:
                    status, body, content_type = 500, str(exc).encode("utf-8"), "text/plain"
                self.send_response(int(status))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def request_count(self) -> int:
        with self.lock:
            return len(self.requests)

    def drop_next_request(self) -> None:
        with self.lock:
            self._drop_next = True

    def close(self) -> None:
        self.httpd.shutdown()
        self.thread.join(timeout=2.0)
        self.httpd.server_close()

    def __enter__(self) -> _MockTtsHttpServer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class TestIrodoriTtsBackend(unittest.TestCase):
    def test_first_clause_default_and_explicit_steps(self) -> None:
        with _MockTtsHttpServer() as server:
            backend = IrodoriTtsBackend(server.url)
            try:
                self.assertEqual(backend.synthesize(_request("最初です", is_first_clause=True)), b"wav")
                self.assertEqual(backend.synthesize(_request("次です", is_first_clause=False)), b"wav")
                self.assertEqual(backend.synthesize(_request("明示です", steps=7)), b"wav")
            finally:
                backend.close()
        steps = [item["json"]["steps"] for item in server.requests]
        self.assertEqual(steps, [4, 4, 7])
        self.assertTrue(all(item["json"]["voice"] == "tofu" for item in server.requests))
        self.assertTrue(all(item["json"]["seed"] == 2 for item in server.requests))

    def test_http400_falls_back_to_speed_1_once(self) -> None:
        def responder(item: dict[str, object]) -> tuple[int, bytes, str]:
            if item["json"]["speed"] != 1.0:
                return 400, b'{"error":"too short"}', "application/json"
            return 200, b"wav", "audio/wav"

        with _MockTtsHttpServer(responder) as server:
            backend = IrodoriTtsBackend(server.url)
            try:
                self.assertEqual(backend.synthesize(_request("短い", speed=1.4)), b"wav")
            finally:
                backend.close()
        speeds = [item["json"]["speed"] for item in server.requests]
        self.assertEqual(speeds, [1.4, 1.0])

    def test_broken_keep_alive_connection_is_retried_once(self) -> None:
        with _MockTtsHttpServer() as server:
            backend = IrodoriTtsBackend(server.url)
            try:
                server.drop_next_request()
                self.assertEqual(backend.synthesize(_request("切断確認")), b"wav")
            finally:
                backend.close()
        self.assertEqual(server.request_count(), 2)

    def test_voice_tags_and_instructions_are_forwarded(self) -> None:
        with _MockTtsHttpServer() as server:
            backend = IrodoriTtsBackend(server.url)
            pipeline = TtsPipeline(backend, trim_silence=False)
            try:
                result = pipeline.synthesize(
                    "[cheerful]トウフです。[motion:smile]",
                    instructions="楽しそうに話す",
                )
            finally:
                pipeline.close()
                backend.close()
        self.assertIsNotNone(result)
        body = server.requests[0]["json"]
        self.assertIn("[cheerful]", body["input"])
        self.assertNotIn("[motion:", body["input"])
        self.assertEqual(body["instructions"], "楽しそうに話す")
        self.assertEqual(result.spoken_text, body["input"])
        self.assertEqual(result.instructions, "楽しそうに話す")
        self.assertEqual(result.backend_name, "irodori")


class TestOpenAICompatTtsBackend(unittest.TestCase):
    def test_voice_tags_are_removed_and_payload_is_openai_compatible(self) -> None:
        with _MockTtsHttpServer() as server:
            backend = OpenAICompatTtsBackend(server.url, model="tts-x", voice="narrator")
            self.assertFalse(backend.supports_voice_tags)
            self.assertFalse(backend.supports_instructions)
            pipeline = TtsPipeline(backend, trim_silence=False)
            try:
                result = pipeline.synthesize(
                    "[cheerful]こんにちは。[motion:smile]",
                    speed=1.2,
                    instructions="明るく話す",
                )
            finally:
                pipeline.close()
                backend.close()
        self.assertIsNotNone(result)
        body = server.requests[0]["json"]
        self.assertEqual(
            body,
            {
                "model": "tts-x",
                "input": "こんにちは。",
                "voice": "narrator",
                "speed": 1.2,
                "response_format": "wav",
            },
        )
        self.assertIsNone(result.instructions)


class TestVoicevoxTtsBackend(unittest.TestCase):
    def test_audio_query_then_synthesis_and_speed_scale_override(self) -> None:
        audio_query = {"speedScale": 0.8, "pitchScale": 0.1, "intonationScale": 1.0}

        def responder(item: dict[str, object]) -> tuple[int, bytes, str]:
            if item["path"] == "/audio_query":
                return 200, json.dumps(audio_query).encode("utf-8"), "application/json"
            if item["path"] == "/synthesis":
                return 200, b"wav", "audio/wav"
            return 404, b"not found", "text/plain"

        with _MockTtsHttpServer(responder) as server:
            backend = VoicevoxTtsBackend(server.url, speaker=3)
            try:
                self.assertEqual(backend.synthesize(_request("音声合成です", speed=1.25)), b"wav")
            finally:
                backend.close()
        self.assertEqual([item["path"] for item in server.requests], ["/audio_query", "/synthesis"])
        query_item, synthesis_item = server.requests
        self.assertEqual(query_item["query"], {"text": "音声合成です", "speaker": "3"})
        self.assertEqual(synthesis_item["query"], {"speaker": "3"})
        self.assertEqual(synthesis_item["json"]["speedScale"], 1.25)
        self.assertEqual(synthesis_item["json"]["pitchScale"], 0.1)
        self.assertEqual(synthesis_item["json"]["intonationScale"], 1.0)


class TestTtsPipelineCache(unittest.TestCase):
    def test_prefetch_inflight_future_and_ttl_cache_are_reused(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def responder(item: dict[str, object]) -> tuple[int, bytes, str]:
            entered.set()
            if not release.wait(timeout=2.0):
                return 500, b"timeout", "text/plain"
            return 200, b"wav", "audio/wav"

        with _MockTtsHttpServer(responder) as server:
            backend = IrodoriTtsBackend(server.url)
            pipeline = TtsPipeline(backend, trim_silence=False, cache_ttl_s=30.0)
            holder: dict[str, object] = {}

            def run_synthesize() -> None:
                try:
                    holder["result"] = pipeline.synthesize("キャッシュ確認です。", speed=1.1, is_first_clause=True)
                except BaseException as exc:
                    holder["error"] = exc

            try:
                prefetched = pipeline.prefetch_first_clause("キャッシュ確認です。", speed=1.1)
                self.assertTrue(entered.wait(timeout=2.0))
                worker = threading.Thread(target=run_synthesize)
                worker.start()
                time.sleep(0.05)
                release.set()
                worker.join(timeout=2.0)
                self.assertFalse(worker.is_alive())
                if "error" in holder:
                    raise holder["error"]
                first = prefetched.result(timeout=2.0)
                second = holder.get("result")
                self.assertIsNotNone(first)
                self.assertIsNotNone(second)
                self.assertFalse(first.cache_hit)
                self.assertTrue(second.cache_hit)
                self.assertEqual(server.request_count(), 1)
                third = pipeline.synthesize("キャッシュ確認です。", speed=1.1, is_first_clause=True)
                self.assertIsNotNone(third)
                self.assertTrue(third.cache_hit)
                self.assertEqual(server.request_count(), 1)
            finally:
                release.set()
                pipeline.close()
                backend.close()

    def test_prefetch_first_clause_holds_and_releases_gpu_gate(self) -> None:
        class BlockingBackend:
            name = "blocking"
            supports_voice_tags = True
            supports_instructions = True

            def __init__(self) -> None:
                self.entered = threading.Event()
                self.release = threading.Event()

            def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes:
                self.entered.set()
                if not self.release.wait(timeout=2.0):
                    raise TimeoutError("test backend was not released")
                return b"wav"

        backend = BlockingBackend()
        pipeline = TtsPipeline(backend, trim_silence=False, gpu_yield_max_ms=500.0)
        try:
            prefetched = pipeline.prefetch_first_clause("GPU ゲート確認です。")
            self.assertTrue(backend.entered.wait(timeout=2.0))
            timer = threading.Timer(0.05, backend.release.set)
            timer.start()
            elapsed = pipeline.wait_for_first_clause_gpu()
            timer.join(timeout=1.0)
            self.assertGreaterEqual(elapsed, 25.0)
            self.assertLess(elapsed, 300.0)
            self.assertIsNotNone(prefetched.result(timeout=2.0))
            self.assertEqual(pipeline.wait_for_first_clause_gpu(), 0.0)
        finally:
            backend.release.set()
            pipeline.close()

    def test_completed_cache_expires_after_ttl(self) -> None:
        backend = _StaticBackend(b"wav")
        pipeline = TtsPipeline(backend, trim_silence=False, cache_ttl_s=0.02)
        try:
            first = pipeline.synthesize("TTL 確認です。")
            second = pipeline.synthesize("TTL 確認です。")
            time.sleep(0.05)
            third = pipeline.synthesize("TTL 確認です。")
        finally:
            pipeline.close()
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertFalse(third.cache_hit)
        self.assertEqual(backend.calls, 2)


class _StaticBackend:
    name = "static"
    supports_voice_tags = True
    supports_instructions = True

    def __init__(self, wav: bytes) -> None:
        self.wav = wav
        self.calls = 0

    def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes:
        self.calls += 1
        return self.wav


class TestTtsPipelineTrim(unittest.TestCase):
    def test_leading_and_trailing_silence_are_trimmed_to_configured_rolls(self) -> None:
        sr = 16000
        lead = np.zeros(int(sr * 0.600), dtype=np.float32)
        t = np.arange(int(sr * 0.300), dtype=np.float32) / sr
        tone = (0.2 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        trail = np.zeros(int(sr * 0.800), dtype=np.float32)
        original = _wav_bytes(np.concatenate([lead, tone, trail]), sr)
        backend = _StaticBackend(original)
        pipeline = TtsPipeline(
            backend,
            trim_silence=True,
            pre_roll_ms=15.0,
            post_roll_ms=55.0,
            fade_in_ms=3.0,
            fade_out_ms=8.0,
        )
        try:
            result = pipeline.synthesize("トリム確認です。")
        finally:
            pipeline.close()
        self.assertIsNotNone(result)
        self.assertEqual(backend.calls, 1)
        self.assertNotEqual(result.wav_bytes, original)
        arr, out_sr = _read_wav_mono(result.wav_bytes)
        self.assertEqual(out_sr, sr)
        duration_ms = arr.size / sr * 1000.0
        self.assertGreaterEqual(duration_ms, 330.0)
        self.assertLessEqual(duration_ms, 440.0)
        nonzero = np.flatnonzero(np.abs(arr) > 1e-5)
        self.assertTrue(nonzero.size)
        leading_ms = int(nonzero[0]) / sr * 1000.0
        trailing_ms = int(arr.size - nonzero[-1] - 1) / sr * 1000.0
        self.assertGreaterEqual(leading_ms, 3.0)
        self.assertLessEqual(leading_ms, 30.0)
        self.assertGreaterEqual(trailing_ms, 40.0)
        self.assertLessEqual(trailing_ms, 80.0)


class TestFirstClauseGpuGate(unittest.TestCase):
    def test_finish_releases_waiter_immediately(self) -> None:
        gate = FirstClauseGpuGate()
        gen = gate.begin_first_clause()
        timer = threading.Timer(0.05, gate.finish_first_clause, args=(gen,))
        timer.start()
        elapsed = gate.wait_if_active(timeout_ms=500.0)
        timer.join(timeout=1.0)
        self.assertGreaterEqual(elapsed, 25.0)
        self.assertLess(elapsed, 200.0)
        self.assertEqual(gate.wait_if_active(timeout_ms=20.0), 0.0)

    def test_timeout_is_bounded(self) -> None:
        gate = FirstClauseGpuGate()
        gen = gate.begin_first_clause()
        try:
            elapsed = gate.wait_if_active(timeout_ms=25.0)
            self.assertGreaterEqual(elapsed, 10.0)
            self.assertLess(elapsed, 150.0)
        finally:
            gate.finish_first_clause(gen)

    def test_cancel_all_releases_waiter_and_disabled_gate_never_waits(self) -> None:
        gate = FirstClauseGpuGate()
        gate.begin_first_clause()
        timer = threading.Timer(0.05, gate.cancel_all)
        timer.start()
        elapsed = gate.wait_if_active(timeout_ms=500.0)
        timer.join(timeout=1.0)
        self.assertGreaterEqual(elapsed, 25.0)
        self.assertLess(elapsed, 200.0)

        disabled = FirstClauseGpuGate(enabled=False)
        disabled.begin_first_clause()
        self.assertEqual(disabled.wait_if_active(timeout_ms=100.0), 0.0)


class TestFactory(unittest.TestCase):
    def test_factory_creates_supported_backends_and_rejects_unknown_kind(self) -> None:
        self.assertIsInstance(create_tts_backend("irodori", "http://127.0.0.1:1"), IrodoriTtsBackend)
        self.assertIsInstance(create_tts_backend("openai", "http://127.0.0.1:1"), OpenAICompatTtsBackend)
        self.assertIsInstance(create_tts_backend("voicevox", "http://127.0.0.1:1"), VoicevoxTtsBackend)
        with self.assertRaises(ValueError):
            create_tts_backend("unknown", "http://127.0.0.1:1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
