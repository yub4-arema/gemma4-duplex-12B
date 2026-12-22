"""Stdlib-unittest checks for the v0.9.4 guard tick scale and `client.config` handshake."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
import tempfile
import time
import unittest
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from tofu_duplex.probe import OptionCProbe
from tofu_duplex.proactive import ProactiveConfig
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, TURN_END
from tofu_duplex.server import (
    STEP_SAMPLES,
    SUBSTEP_SAMPLES,
    DuplexRuntime,
    GuardConfig,
    ListeningGuard,
    create_app,
)
from tofu_duplex.session import DuplexSession

try:
    from .test_v093_integration_low_latency import GEN_TOKEN, FakeProbeEngine, pcm, write_readout_bundle
    from .test_v093_runtime_units import ControlListenEngine
    from .test_v093_tts_pipeline import _MockTtsHttpServer
except ImportError:
    from test_v093_integration_low_latency import GEN_TOKEN, FakeProbeEngine, pcm, write_readout_bundle
    from test_v093_runtime_units import ControlListenEngine
    from test_v093_tts_pipeline import _MockTtsHttpServer


REPLY_TEXT = "あabcdefghijklmnopqr"
REPLY_TOKENS = [GEN_TOKEN + idx for idx in range(19)] + [TURN_END]


def _pcm16_bytes(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2").tobytes()


def _silent_step() -> np.ndarray:
    return np.zeros(STEP_SAMPLES, dtype=np.float32)


def _voiced_step() -> np.ndarray:
    return np.full(STEP_SAMPLES, 0.1, dtype=np.float32)


def _receive_until(ws, kind: str) -> dict:
    for _ in range(80):
        msg = ws.receive_json()
        if msg.get("type") == kind:
            return msg
    raise AssertionError(f"never received {kind}")


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _drive_reply(ws, utterance_id: int) -> None:
    for chunk in (
        pcm(0.12, SUBSTEP_SAMPLES),
        pcm(0.12, SUBSTEP_SAMPLES),
        pcm(0.4, SUBSTEP_SAMPLES),
        pcm(0.4, SUBSTEP_SAMPLES),
    ):
        ws.send_bytes(_pcm16_bytes(chunk))
    done = _receive_until(ws, "reply.done")
    assert done["utterance_id"] == utterance_id


class ScriptedProbeEngine(FakeProbeEngine):
    """FakeProbeEngine whose generation logits are re-armable for repeated replies."""

    def __init__(self) -> None:
        super().__init__()
        self.reply_script: list[int] = []
        self.reply_index = 0

    def arm_reply(self, token_ids: Sequence[int]) -> None:
        self.reply_script = [int(token) for token in token_ids]
        self.reply_index = 0

    def get_last_logits(self) -> np.ndarray:
        logits = np.full(self.vocab_size, -20.0, dtype=np.float32)
        if self.reply_script:
            token = self.reply_script[min(self.reply_index, len(self.reply_script) - 1)]
            logits[token] = 20.0
            self.reply_index += 1
        return logits


class TestListeningGuardTickScale(unittest.TestCase):
    def test_silence_guard_fires_act_idle_in_exactly_six_full_steps(self) -> None:
        guard = ListeningGuard(GuardConfig(silence_ticks=6, max_listen_seconds=0.0), tick_scale=1)
        for idx in range(6):
            force, name = guard.decide(
                _silent_step(),
                playing=False,
                speech_seen=False,
                listening_seconds=idx * 0.24,
            )
            if idx < 5:
                self.assertIsNone(force)
                self.assertIsNone(name)
            else:
                self.assertEqual(force, ACT_IDLE)
                self.assertEqual(name, "silence")
        self.assertEqual(guard.silent_ticks, 6)

    def test_silence_guard_fires_act_speak_in_exactly_six_full_steps_after_voiced(self) -> None:
        guard = ListeningGuard(GuardConfig(silence_ticks=6, max_listen_seconds=0.0), tick_scale=1)
        for idx in range(2):
            force, name = guard.decide(
                _voiced_step(),
                playing=False,
                speech_seen=True,
                listening_seconds=idx * 0.24,
            )
            self.assertIsNone(force)
            self.assertIsNone(name)
        self.assertTrue(guard.heard)
        for idx in range(6):
            force, name = guard.decide(
                _silent_step(),
                playing=False,
                speech_seen=True,
                listening_seconds=(2 + idx) * 0.24,
            )
            if idx < 5:
                self.assertIsNone(force)
            else:
                self.assertEqual(force, ACT_SPEAK)
                self.assertEqual(name, "silence")

    def test_heard_latches_on_exactly_two_voiced_full_steps(self) -> None:
        guard = ListeningGuard(GuardConfig(silence_ticks=0, max_listen_seconds=0.0), tick_scale=1)
        self.assertFalse(guard.heard)
        guard.observe(_voiced_step())
        self.assertFalse(guard.heard)
        guard.observe(_voiced_step())
        self.assertTrue(guard.heard)
        self.assertEqual(guard.voiced_ticks, 2)

    def test_quiet_run_and_heard_expiry_count_exact_full_steps(self) -> None:
        guard = ListeningGuard(GuardConfig(silence_ticks=0, max_listen_seconds=0.0), tick_scale=1)
        guard.observe(_silent_step())
        self.assertFalse(guard.silent_before_speech)
        guard.observe(_silent_step())
        self.assertTrue(guard.silent_before_speech)

        heard_guard = ListeningGuard(GuardConfig(silence_ticks=0, max_listen_seconds=0.0), tick_scale=1)
        heard_guard.observe(_voiced_step())
        heard_guard.observe(_voiced_step())
        self.assertTrue(heard_guard.heard)
        self.assertTrue(heard_guard.voiced_in_span)
        for idx in range(1, 5):
            force, _name = heard_guard.decide(
                _silent_step(),
                playing=False,
                speech_seen=False,
                listening_seconds=idx * 0.24,
            )
            self.assertIsNone(force)
            if idx < 4:
                self.assertTrue(heard_guard.heard)
                self.assertTrue(heard_guard.voiced_in_span)
            else:
                self.assertFalse(heard_guard.heard)
                self.assertFalse(heard_guard.voiced_in_span)

    def test_is_silent_peek_matches_observe_at_cold_start_and_warmed_noise_floor(self) -> None:
        cfg = GuardConfig(
            silence_dbfs_min=-60.0,
            silence_dbfs_max=-30.0,
            silence_margin_db=6.0,
            noise_floor_min_ticks=5,
            silence_ticks=0,
            max_listen_seconds=0.0,
        )

        def chunk(level_dbfs: float) -> np.ndarray:
            return np.full(STEP_SAMPLES, 10.0 ** (level_dbfs / 20.0), dtype=np.float32)

        for level in (-55.0, -65.0):
            peek_guard = ListeningGuard(cfg, tick_scale=1)
            observe_guard = ListeningGuard(cfg, tick_scale=1)
            self.assertEqual(peek_guard.is_silent_peek(chunk(level)), observe_guard.observe(chunk(level)))

        warm = chunk(-50.0)
        for level in (-46.0, -42.0):
            peek_guard = ListeningGuard(cfg, tick_scale=1)
            observe_guard = ListeningGuard(cfg, tick_scale=1)
            for _ in range(cfg.noise_floor_min_ticks):
                peek_guard.observe(warm)
                observe_guard.observe(warm)
            self.assertEqual(peek_guard.is_silent_peek(chunk(level)), observe_guard.observe(chunk(level)))


class TestSessionGuardP04(unittest.TestCase):
    def test_forced_idle_never_drops_latched_span_with_substep_peek(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            probe = OptionCProbe(write_readout_bundle(Path(tmp) / "probe"))
            engine = FakeProbeEngine()
            session = DuplexSession(engine, probe=probe, substep_peek=True)
            session.start()
            listen = pcm(0.12, STEP_SAMPLES)
            self.assertIsNone(session.step_audio_substep(listen[:SUBSTEP_SAMPLES]))
            onset = session.step_audio_substep(listen[SUBSTEP_SAMPLES:])
            self.assertIsNotNone(onset)
            self.assertTrue(session.speech_seen_in_span)

            guard = ListeningGuard(GuardConfig(silence_ticks=2, max_listen_seconds=0.0), tick_scale=1)
            silent = _silent_step()
            before = session.listening_pcm().size
            for idx in range(3):
                force, _name = guard.decide(
                    silent,
                    playing=session.playing,
                    speech_seen=session.speech_seen_in_span,
                    listening_seconds=session.listening_pcm().size / 16000.0,
                )
                self.assertEqual(force, ACT_IDLE if idx else None)
                res = session.step_audio(
                    silent,
                    force_decision=force,
                    auto=True,
                    veto_listen_if_unheard=guard.silent_before_speech,
                    veto_speak=False,
                    substep_peek=True,
                )
                self.assertIsNotNone(res)
                self.assertEqual(res.decision, ACT_LISTEN)
                self.assertFalse(res.dropped_idle)
                self.assertFalse(res.fallback_speak)
                self.assertTrue(session.speech_seen_in_span)
                self.assertFalse(session.playing)
            self.assertEqual(session.listening_pcm().size, before + 3 * STEP_SAMPLES)


class TestV094Defaults(unittest.TestCase):
    def test_version_tts_speed_first_clause_steps_and_proactive_defaults(self) -> None:
        from fastapi.testclient import TestClient

        self.assertEqual(inspect.signature(DuplexRuntime.__init__).parameters["tts_default_speed"].default, 1.0)
        self.assertEqual(inspect.signature(create_app).parameters["tts_default_speed"].default, 1.0)
        self.assertEqual(inspect.signature(create_app).parameters["tts_first_clause_steps"].default, 4)

        app = create_app(ControlListenEngine(), tts_url="http://127.0.0.1:9", tts_backend_kind="irodori")
        with TestClient(app) as client:
            health = client.get("/health").json()
            self.assertEqual(health["version"], "0.9.4")
            self.assertEqual(app.openapi()["info"]["version"], "0.9.4")
            self.assertEqual(app.state.runtime.tts_default_speed, 1.0)
            self.assertEqual(health["tts_first_clause_steps"], 4)
            self.assertEqual(app.state.runtime.proactive_cfg.max_consecutive_initiatives, 1)
            pipeline = app.state.runtime.tts_pipeline
            self.assertIsNotNone(pipeline)
            self.assertEqual(pipeline.pre_roll_ms, 20.0)
            self.assertEqual(pipeline.post_roll_ms, 210.0)
            self.assertEqual(pipeline.comma_post_roll_ms, 100.0)
            self.assertEqual(pipeline.sentence_post_roll_ms, 210.0)


class TestClientConfigTtsSpeed(unittest.TestCase):
    def test_client_config_updates_and_clamps_prefetch_speed(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmp, _MockTtsHttpServer(
            lambda _item: (200, b"wav", "audio/wav")
        ) as tts_server:
            probe = OptionCProbe(write_readout_bundle(Path(tmp) / "probe"))
            engine = ScriptedProbeEngine()
            app = create_app(
                engine,
                probe=probe,
                tts_url=tts_server.url,
                trim_tts_silence=False,
                stream_reply=False,
                substep_peek=True,
                guard_cfg=GuardConfig(silence_ticks=0, max_listen_seconds=0.0),
                proactive_cfg=ProactiveConfig(
                    continuation_enabled=False,
                    initiative_enabled=False,
                    max_consecutive_initiatives=0,
                ),
            )
            with TestClient(app) as client:
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json({"type": "session.start", "pcm_format": "int16", "system_text": "固定"})
                    _receive_until(ws, "session.ready")
                    for bad in ("fast", True, 10**400):
                        ws.send_json({"type": "client.config", "tts_speed": bad})
                    for idx, (requested, expected) in enumerate(
                        ((1.15, 1.15), (0.1, 0.5), (9.0, 2.0)), start=1
                    ):
                        ws.send_json({"type": "client.config", "tts_speed": requested})
                        engine.arm_reply(REPLY_TOKENS)
                        _drive_reply(ws, idx)
                        self.assertTrue(
                            _wait_for(lambda: tts_server.request_count() >= idx),
                            f"TTS request {idx} did not arrive",
                        )
                        body = tts_server.requests[idx - 1]["json"]
                        self.assertEqual(body["speed"], expected)
                        self.assertEqual(body["steps"], 4)
                        if idx < 3:
                            ws.send_json(
                                {
                                    "type": "playback.stopped",
                                    "playback_id": f"u{idx}",
                                    "spokenPrefix": REPLY_TEXT,
                                }
                            )
                            _receive_until(ws, "listening.resumed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
