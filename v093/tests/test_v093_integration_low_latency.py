"""Stdlib-unittest integration checks for the v0.9.3 low-latency path."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = SRC / "tofu_duplex"
sys.path.insert(0, str(SRC))

from tofu_duplex.probe import HEAD_CLASSES, LISTENING, PLAYING, OptionCProbe  # noqa: E402
from tofu_duplex.protocol import ACT_SPEAK, AUDIO_FRAME_SAMPLES, AUDIO_PAD_ID, STEP_FRAMES, TURN_END  # noqa: E402
from tofu_duplex.server import SentenceCutter, create_app  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402
from tofu_duplex.tts_pipeline import FirstClauseGpuGate  # noqa: E402

try:
    from .test_v093_probe_peek_and_tags import write_bundle as write_random_bundle
    from .test_v093_runtime_units import ControlListenEngine, _firewall_violations
    from .test_v093_tts_pipeline import _MockTtsHttpServer
except ImportError:
    from test_v093_probe_peek_and_tags import write_bundle as write_random_bundle
    from test_v093_runtime_units import ControlListenEngine, _firewall_violations
    from test_v093_tts_pipeline import _MockTtsHttpServer

DIM = 8
FRAME_SAMPLES = AUDIO_FRAME_SAMPLES
SUBSTEP_SAMPLES = 3 * FRAME_SAMPLES
STEP_SAMPLES = STEP_FRAMES * FRAME_SAMPLES
GEN_TOKEN = 50000


def embed_frame(frame: np.ndarray, dim: int = DIM) -> np.ndarray:
    peak = float(np.abs(frame).max())
    out = np.zeros(dim, dtype=np.float32)
    out[0 if peak < 0.05 else 1 if peak < 0.25 else 2] = 10.0
    if dim > 3:
        out[3] = 10.0 if frame[0] < 0.0 else 0.0
    if dim > 4:
        out[4] = float(np.sqrt(np.mean(frame * frame)))
    for idx in range(5, dim):
        out[idx] = peak * (idx + 1)
    return out


class FakeCfg:
    max_audio_span_tokens = 500


class FakeProbeEngine:
    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.cfg = FakeCfg()
        self.vocab_size = 262144
        self.n_embd_out = dim
        self.logit_script: list[int] = []
        self.reset()

    def reset(self) -> None:
        self.kv: list[int] = []
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._frames: list[np.ndarray] = []
        self._logit_calls = 0

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        self.kv = self.kv[:pos]
        self.cur_pos = len(self.kv)
        self.in_audio_span = False
        self.audio_span_tokens = 0

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        return [1000 + ord(ch) for ch in text]

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        token_id = int(token_id)
        if token_id == GEN_TOKEN:
            return "あ"
        if GEN_TOKEN < token_id < GEN_TOKEN + 100:
            return chr(ord("a") + (token_id - GEN_TOKEN - 1) % 26)
        return ""

    def is_eog(self, token_id: int) -> bool:
        return int(token_id) == TURN_END

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        toks = [int(t) for t in tokens]
        self.kv.extend(toks)
        self.cur_pos = len(self.kv)
        return len(toks)

    def get_last_logits(self) -> np.ndarray:
        logits = np.full(self.vocab_size, -20.0, dtype=np.float32)
        if self.logit_script:
            token = self.logit_script[min(self._logit_calls, len(self.logit_script) - 1)]
            logits[token] = 20.0
            self._logit_calls += 1
        return logits

    def open_audio_span(self, prefix_ids: Sequence[int]) -> int:
        n = self.decode_tokens(prefix_ids)
        self.in_audio_span = True
        self.audio_span_tokens = 0
        return n

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False, compute_embeddings: bool = False) -> int:
        pcm = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        n = pcm.size // FRAME_SAMPLES
        frames = [embed_frame(pcm[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES], self.dim) for i in range(n)]
        self._frames = frames if compute_embeddings else []
        self.kv.extend([AUDIO_PAD_ID] * n)
        self.cur_pos = len(self.kv)
        self.audio_span_tokens += n
        return n

    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int:
        self.in_audio_span = False
        return self.decode_tokens(tail_ids)

    def get_last_n_embeddings(self, n: int) -> np.ndarray:
        if n > len(self._frames):
            raise RuntimeError(f"{n} hidden states requested, {len(self._frames)} computed")
        return np.stack(self._frames[-n:])


def readout_member() -> tuple[dict, dict[str, np.ndarray]]:
    eye = np.eye(DIM, dtype=np.float32)
    zero = np.zeros(DIM, dtype=np.float32)
    weights = {
        "body.0.weight": eye,
        "body.0.bias": zero,
        "body.1.weight": np.ones(DIM, dtype=np.float32),
        "body.1.bias": zero,
        "head.0.weight": eye,
        "head.0.bias": zero,
        "head.2.weight": 8.0 * eye[:3],
        "head.2.bias": np.zeros(3, dtype=np.float32),
    }
    return {"arch": "mlp", "norm": "none", "hidden": DIM}, weights


def write_readout_bundle(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    spec, weights = readout_member()
    arrays: dict[str, np.ndarray] = {}
    heads = {}
    for name in (LISTENING, PLAYING):
        arrays.update({f"{name}.0.{key}": value for key, value in weights.items()})
        heads[name] = {"classes": list(HEAD_CLASSES[name]), "members": [spec]}
    cfg = {"version": 1, "feature_mode": "last1", "embedding_dim": DIM, "heads": heads}
    np.savez(path / "probe_weights.npz", **arrays)
    (path / "probe_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def write_gru_bundle(path: Path) -> Path:
    write_random_bundle(path, kind="gru", members_per_head=1, include_backchannel=False)
    cfg_path = path / "probe_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["listening_bias"] = {"ACT_LISTEN": 50.0}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def pcm(level: float, samples: int) -> np.ndarray:
    return np.full(samples, level, dtype=np.float32)


class TestSubstepPeek(unittest.TestCase):
    def test_240ms_boundary_logits_bitmatch_with_and_without_substep_peek(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_gru_bundle(Path(tmp) / "gru")
            rows: list[list[tuple[int, dict[int, float]]]] = []
            for substep in (False, True):
                probe = OptionCProbe(bundle)
                engine = FakeProbeEngine(dim=probe.embedding_dim)
                session = DuplexSession(engine, probe=probe, substep_peek=substep)
                session.start()
                got: list[tuple[int, dict[int, float]]] = []
                for _ in range(4):
                    whole = pcm(0.12, STEP_SAMPLES)
                    if substep:
                        for half in (whole[:SUBSTEP_SAMPLES], whole[SUBSTEP_SAMPLES:]):
                            res = session.step_audio_substep(half)
                            if res is not None:
                                got.append((res.decision, dict(res.logits_summary)))
                    else:
                        res = session.step_audio(whole, substep_peek=False)
                        self.assertIsNotNone(res)
                        got.append((res.decision, dict(res.logits_summary)))
                rows.append(got)
            self.assertEqual(len(rows[0]), len(rows[1]))
            for want, got in zip(rows[0], rows[1]):
                self.assertEqual(want[0], got[0])
                self.assertEqual(want[1], got[1])

    def test_early_act_speak_fires_at_first_120ms_substep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_readout_bundle(Path(tmp) / "readout")
            probe = OptionCProbe(bundle)
            engine = FakeProbeEngine()
            session = DuplexSession(engine, probe=probe, substep_peek=True)
            session.start()
            listen = pcm(0.12, STEP_SAMPLES)
            self.assertIsNone(session.step_audio_substep(listen[:SUBSTEP_SAMPLES]))
            onset = session.step_audio_substep(listen[SUBSTEP_SAMPLES:])
            self.assertIsNotNone(onset)
            self.assertTrue(session.speech_seen_in_span)
            early = session.step_audio_substep(pcm(0.4, SUBSTEP_SAMPLES))
            self.assertIsNotNone(early)
            self.assertEqual(early.decision, ACT_SPEAK)

    def test_generate_reply_first_clause_wait_hook_can_yield_to_gpu_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_readout_bundle(Path(tmp) / "readout")
            probe = OptionCProbe(bundle)
            engine = FakeProbeEngine()
            cfg = SessionConfig(temperature=0.0)
            session = DuplexSession(engine, probe=probe, cfg=cfg, substep_peek=True)
            session.start()
            listen = pcm(0.12, STEP_SAMPLES)
            session.step_audio_substep(listen[:SUBSTEP_SAMPLES])
            session.step_audio_substep(listen[SUBSTEP_SAMPLES:])
            speak = session.step_audio_substep(pcm(0.4, SUBSTEP_SAMPLES))
            self.assertIsNotNone(speak)
            self.assertEqual(speak.decision, ACT_SPEAK)
            engine.logit_script = [GEN_TOKEN + idx for idx in range(19)] + [TURN_END]

            gate = FirstClauseGpuGate()
            waits: list[float] = []
            pieces_seen = 0
            timer: threading.Timer | None = None

            def wait_hook() -> float:
                waits.append(gate.wait_if_active())
                return waits[-1]

            def on_token(_piece: str) -> None:
                nonlocal pieces_seen, timer
                pieces_seen += 1
                # The session's own 18-character first-clause flushing must not stop the GPU-yield
                # hook before the server's streaming SentenceCutter closes the first spoken clause.
                if pieces_seen == 19:
                    gen = gate.begin_first_clause()
                    timer = threading.Timer(0.04, gate.finish_first_clause, args=(gen,))
                    timer.start()

            result = session.generate_reply(on_token=on_token, on_first_clause_wait=wait_hook)
            if timer is not None:
                timer.join(timeout=1.0)
            self.assertEqual(pieces_seen, 19)
            self.assertEqual(len(result.text), 19)
            self.assertTrue(waits)
            self.assertGreaterEqual(max(waits), 5.0)
            self.assertLess(max(waits), 200.0)


class TestTtsPipelineServerIntegration(unittest.TestCase):
    def test_v1_tts_hits_inflight_first_clause_prefetch_even_with_explicit_steps(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def responder(item: dict[str, object]) -> tuple[int, bytes, str]:
            entered.set()
            if not release.wait(timeout=2.0):
                return 500, b"timeout", "text/plain"
            return 200, b"wav", "audio/wav"

        with _MockTtsHttpServer(responder) as tts_server, tempfile.TemporaryDirectory() as tmp:
            app = create_app(ControlListenEngine(), tts_url=tts_server.url, log_dir=tmp, trim_tts_silence=False)
            from fastapi.testclient import TestClient

            with TestClient(app) as client:
                pipeline = app.state.runtime.tts_pipeline
                self.assertIsNotNone(pipeline)
                prefetched = pipeline.prefetch_first_clause("プリフェッチ確認です。", speed=1.05)
                self.assertTrue(entered.wait(timeout=2.0))
                holder: dict[str, object] = {}

                def call_endpoint() -> None:
                    holder["response"] = client.post(
                        "/v1/tts",
                        json={
                            "text": "プリフェッチ確認です。",
                            "speed": 1.05,
                            "steps": 4,
                            "is_first_clause": True,
                            "clause_index": 0,
                        },
                    )

                worker = threading.Thread(target=call_endpoint)
                worker.start()
                time.sleep(0.05)
                release.set()
                worker.join(timeout=3.0)
                self.assertFalse(worker.is_alive())
                self.assertIsNotNone(prefetched.result(timeout=2.0))
                response = holder.get("response")
                self.assertIsNotNone(response)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, b"wav")
                self.assertEqual(tts_server.request_count(), 1)
            events = (Path(tmp) / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"cache_hit": true', events)


class TestSentenceCutterEarlyCut(unittest.TestCase):
    def test_first_comma_cut_now_uses_four_visible_chars(self) -> None:
        cutter = SentenceCutter()
        self.assertEqual(cutter.push("そうだよね、"), ["そうだよね、"])

    def test_natural_first_clause_breaks_at_safe_japanese_boundaries(self) -> None:
        cases = (
            "実は最近ちょっと大変ですね",
            "今日は課題が多いですが",
            "明日は早いので",
            "彼から",
        )
        for text in cases:
            with self.subTest(text=text):
                cutter = SentenceCutter()
                want = [text] if len(text) >= 10 or text.endswith("、") else []
                self.assertEqual(cutter.push(text), want)
        cutter = SentenceCutter()
        self.assertEqual(cutter.push("そうですね"), [])

    def test_firewall_has_zero_violations(self) -> None:
        violations = _firewall_violations((PKG / "server.py").read_text(encoding="utf-8"), str(PKG / "server.py"))
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
