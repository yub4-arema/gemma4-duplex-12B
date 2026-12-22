"""Stdlib-unittest checks for v0.9.4 TTS cache speed normalization, defaults, and talk_ui client config."""

from __future__ import annotations

import inspect
import io
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from tofu_duplex.tts_pipeline import (
    IrodoriTtsBackend,
    TtsPipeline,
    TtsSynthRequest,
    create_tts_backend,
)

TALK_UI = SRC / "tofu_duplex" / "talk_ui.html"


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


def _tone_wav_bytes() -> bytes:
    sr = 16000
    lead = np.zeros(int(sr * 0.600), dtype=np.float32)
    t = np.arange(int(sr * 0.300), dtype=np.float32) / sr
    tone = (0.2 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    trail = np.zeros(int(sr * 0.800), dtype=np.float32)
    return _wav_bytes(np.concatenate([lead, tone, trail]), sr)


class _RecordingBackend:
    name = "recording"
    supports_voice_tags = True
    supports_instructions = True

    def __init__(
        self,
        entered: threading.Event | None = None,
        release: threading.Event | None = None,
        wav_bytes: bytes | None = None,
    ) -> None:
        self.calls = 0
        self.speeds: list[float] = []
        self.requests: list[TtsSynthRequest] = []
        self._entered = entered
        self._release = release
        self._wav_bytes = wav_bytes

    def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes:
        self.calls += 1
        self.speeds.append(float(req.speed))
        self.requests.append(req)
        if self._entered is not None:
            self._entered.set()
        if self._release is not None:
            self._release.wait(timeout=5.0)
        if self._wav_bytes is not None:
            return self._wav_bytes
        return f"wav@{req.speed}".encode("utf-8")


class TestV094ConstructorDefaults(unittest.TestCase):
    def test_backend_and_pipeline_defaults_match_production(self) -> None:
        backend = IrodoriTtsBackend("http://127.0.0.1:1")
        try:
            self.assertEqual(backend.first_clause_steps, 4)
        finally:
            backend.close()
        factory_backend = create_tts_backend("irodori", "http://127.0.0.1:1")
        try:
            self.assertEqual(factory_backend.first_clause_steps, 4)
        finally:
            factory_backend.close()

        pipeline = TtsPipeline(_RecordingBackend())
        try:
            self.assertEqual(pipeline.pre_roll_ms, 20.0)
            self.assertEqual(pipeline.post_roll_ms, 210.0)
            self.assertEqual(pipeline.comma_post_roll_ms, 100.0)
            self.assertIsNone(pipeline.sentence_post_roll_ms)
        finally:
            pipeline.close()

    def test_signature_defaults_match(self) -> None:
        sig = inspect.signature(IrodoriTtsBackend.__init__)
        self.assertEqual(sig.parameters["first_clause_steps"].default, 4)
        sig = inspect.signature(create_tts_backend)
        self.assertEqual(sig.parameters["first_clause_steps"].default, 4)
        sig = inspect.signature(TtsPipeline.__init__)
        self.assertEqual(sig.parameters["pre_roll_ms"].default, 20.0)
        self.assertEqual(sig.parameters["post_roll_ms"].default, 210.0)
        self.assertEqual(sig.parameters["comma_post_roll_ms"].default, 100.0)
        self.assertIsNone(sig.parameters["sentence_post_roll_ms"].default)


class TestV094CacheSpeedKey(unittest.TestCase):
    def test_prefetch_speed_float_artifact_hits_synthesize(self) -> None:
        backend = _RecordingBackend()
        pipeline = TtsPipeline(backend, trim_silence=False)
        try:
            prefetched = pipeline.prefetch_first_clause("速度丸め確認です。", speed=1.0)
            self.assertIsNotNone(prefetched.result(timeout=5.0))
            result = pipeline.synthesize("速度丸め確認です。", speed=1.0000001, is_first_clause=True)
        finally:
            pipeline.close()
        self.assertIsNotNone(result)
        self.assertTrue(result.cache_hit)
        self.assertEqual(result.wav_bytes, b"wav@1.0")
        self.assertEqual(backend.calls, 1)
        self.assertGreaterEqual(pipeline.cache_stats.get("cache_hit", 0), 1)

    def test_distinct_speeds_miss_and_record_speed_mismatch(self) -> None:
        backend = _RecordingBackend()
        pipeline = TtsPipeline(backend, trim_silence=False)
        try:
            prefetched = pipeline.prefetch_first_clause("速度不一致確認です。", speed=1.0)
            self.assertIsNotNone(prefetched.result(timeout=5.0))
            result = pipeline.synthesize("速度不一致確認です。", speed=1.05, is_first_clause=True)
        finally:
            pipeline.close()
        self.assertIsNotNone(result)
        self.assertFalse(result.cache_hit)
        self.assertEqual(result.wav_bytes, b"wav@1.05")
        self.assertEqual(backend.calls, 2)
        self.assertEqual(backend.speeds, [1.0, 1.05])
        self.assertGreaterEqual(pipeline.cache_stats.get("speed_mismatch", 0), 1)
        self.assertEqual(pipeline.last_cache_reason, "speed_mismatch")

    def test_prefetch_hit_inflight_hit_and_cold_miss_reasons(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        backend = _RecordingBackend(entered=entered, release=release)
        pipeline = TtsPipeline(backend, trim_silence=False)
        try:
            first = pipeline.prefetch_first_clause("理由確認です。", speed=1.0)
            self.assertTrue(entered.wait(timeout=5.0))
            second = pipeline.prefetch_first_clause("理由確認です。", speed=1.0)
            self.assertIs(second, first)
            self.assertGreaterEqual(pipeline.cache_stats.get("inflight_hit", 0), 1)
            release.set()
            self.assertIsNotNone(first.result(timeout=5.0))

            third = pipeline.prefetch_first_clause("理由確認です。", speed=1.0)
            hit = third.result(timeout=5.0)
            self.assertIsNotNone(hit)
            self.assertTrue(hit.cache_hit)
            self.assertGreaterEqual(pipeline.cache_stats.get("cache_hit", 0), 1)

            cold = pipeline.synthesize("全く別の文です。", speed=1.0)
            self.assertIsNotNone(cold)
            self.assertFalse(cold.cache_hit)
            self.assertGreaterEqual(pipeline.cache_stats.get("cold_miss", 0), 1)
            self.assertEqual(pipeline.last_cache_reason, "cold_miss")
        finally:
            release.set()
            pipeline.close()


class TestV094TrimRollDefaults(unittest.TestCase):
    def test_default_sentence_trim_uses_post_roll_210(self) -> None:
        backend = _RecordingBackend(wav_bytes=_tone_wav_bytes())
        pipeline = TtsPipeline(backend, trim_silence=True)
        try:
            result = pipeline.synthesize("トリム確認です。")
        finally:
            pipeline.close()
        self.assertIsNotNone(result)
        arr, sr = _read_wav_mono(result.wav_bytes)
        nonzero = np.flatnonzero(np.abs(arr) > 1e-5)
        self.assertTrue(nonzero.size)
        trailing_ms = int(arr.size - nonzero[-1] - 1) / sr * 1000.0
        self.assertGreaterEqual(trailing_ms, 185.0)
        self.assertLessEqual(trailing_ms, 245.0)

    def test_explicit_post_roll_ms_is_not_overridden_for_sentences(self) -> None:
        backend = _RecordingBackend(wav_bytes=_tone_wav_bytes())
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
        arr, sr = _read_wav_mono(result.wav_bytes)
        duration_ms = arr.size / sr * 1000.0
        self.assertGreaterEqual(duration_ms, 330.0)
        self.assertLessEqual(duration_ms, 440.0)
        nonzero = np.flatnonzero(np.abs(arr) > 1e-5)
        self.assertTrue(nonzero.size)
        trailing_ms = int(arr.size - nonzero[-1] - 1) / sr * 1000.0
        self.assertGreaterEqual(trailing_ms, 40.0)
        self.assertLessEqual(trailing_ms, 90.0)


class TestV094TalkUiClientConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.html = TALK_UI.read_text(encoding="utf-8")

    def test_speed_slider_defaults_to_1(self) -> None:
        m = re.search(r'<input id="speed"[^>]*>', self.html)
        self.assertIsNotNone(m)
        self.assertIn('value="1.0"', m.group(0))
        m = re.search(r'<output id="speedValue"[^>]*>([^<]*)</output>', self.html)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1).strip(), "1.00")

    def test_send_client_config_helper_and_wiring(self) -> None:
        self.assertRegex(self.html, r"function sendClientConfig\(\)")
        self.assertRegex(self.html, r'tts_speed:\s*Number\(\$\("speed"\)\.value\)')
        self.assertIn('"client.config"', self.html)
        self.assertRegex(
            self.html,
            r"ws\.onopen\s*=\s*\(\)\s*=>\s*\{\s*sendClientConfig\(\);\s*startSession\(\);\s*\}",
        )
        self.assertRegex(self.html, r'\$\("speed"\)\.onchange\s*=\s*sendClientConfig')

    def test_inline_script_parses_with_node(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not available")
        m = re.search(r"<script>(.*?)</script>", self.html, re.DOTALL)
        self.assertIsNotNone(m)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(m.group(1))
            script_path = f.name
        try:
            proc = subprocess.run(
                [node, "--check", script_path],
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            Path(script_path).unlink(missing_ok=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
