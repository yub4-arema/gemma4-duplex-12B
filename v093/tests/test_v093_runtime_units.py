"""Stdlib-unittest deterministic checks for v0.9.3 runtime features.

The project venv intentionally does not carry pytest, so this file is executable both as
`python -m unittest v093/tests/test_v093_runtime_units.py` and directly as a script.
"""

from __future__ import annotations

import ast
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = SRC / "tofu_duplex"
DISCORD_MIC_WAV = ROOT.parent / "v092" / "work" / "discord_logs" / "20261221_151759" / "mic_conn1.wav"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "scripts"))

from tofu_duplex.audio_dsp import StreamingAGC, trim_wav_silence
from tofu_duplex.memory import build_memory_update_prompt, clean_memory_summary, compose_system_with_memory, EvictedTurn
from tofu_duplex.protocol import ACT_LISTEN, AUDIO_FRAME_SAMPLES, AUDIO_PAD_ID, STEP_FRAMES, TURN_END
from tofu_duplex.server import GuardConfig, STEP_SAMPLES, create_app, parse_args
from tofu_duplex.tags import prepare_speech, strip_all_tags


def _dbfs(samples: np.ndarray) -> float:
    x = np.asarray(samples, dtype=np.float64)
    return 20.0 * math.log10(max(float(np.sqrt(np.mean(x * x))), 1e-12))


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


def _read_wav_slice(path: Path, start_s: float, end_s: float) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        w.setpos(int(start_s * sr))
        arr = np.frombuffer(w.readframes(int((end_s - start_s) * sr)), dtype="<i2").astype(np.float32) / 32768.0
    return arr, sr


class TestStreamingAGC(unittest.TestCase):
    def test_noise_floor_and_digital_silence_are_not_lifted(self) -> None:
        agc = StreamingAGC(enabled=True)
        floor = np.full(640, 1.5e-5, dtype=np.float32)  # about -96 dBFS RMS
        out_floor = agc.process(floor)
        np.testing.assert_array_equal(out_floor, floor)
        zeros = np.zeros(640, dtype=np.float32)
        np.testing.assert_array_equal(agc.process(zeros), zeros)

    def test_quiet_speech_converges_to_target_band(self) -> None:
        agc = StreamingAGC(enabled=True)
        amp = 10.0 ** (-50.0 / 20.0)
        frame = np.full(640, amp, dtype=np.float32)
        outs = [agc.process(frame) for _ in range(12)]
        tail_db = [_dbfs(x) for x in outs[-6:]]
        self.assertTrue(all(-28.0 <= db <= -20.0 for db in tail_db), tail_db)
        self.assertGreater(float(np.median(tail_db)), -26.5)

    def test_loud_input_is_soft_limited(self) -> None:
        agc = StreamingAGC(enabled=True)
        loud = np.linspace(-1.0, 1.0, 640, dtype=np.float32)
        out = agc.process(loud)
        self.assertLessEqual(float(np.max(np.abs(out))), agc.ceiling)


class TestTrimWavSilence(unittest.TestCase):
    def test_trim_keeps_short_pre_and_post_roll(self) -> None:
        sr = 16000
        lead = np.zeros(int(sr * 0.80), dtype=np.float32)
        tone = np.full(int(sr * 0.40), 0.20, dtype=np.float32)
        trail = np.zeros(int(sr * 0.90), dtype=np.float32)
        original = _wav_bytes(np.concatenate([lead, tone, trail]), sr)
        trimmed = trim_wav_silence(original)
        self.assertNotEqual(trimmed, original)
        arr, out_sr = _read_wav_mono(trimmed)
        self.assertEqual(out_sr, sr)
        duration_ms = len(arr) / sr * 1000.0
        self.assertGreaterEqual(duration_ms, 470.0)
        self.assertLessEqual(duration_ms, 540.0)


class TestTagsAndSpokenPrefix(unittest.TestCase):
    def test_angle_bracket_voice_tag_is_normalized_for_tts(self) -> None:
        speech, _instructions = prepare_speech("<quick gasp>ありがとう。", apply_readings=False)
        self.assertTrue(speech.startswith("[quick gasp]"), speech)
        self.assertNotIn("<quick gasp>", speech)
        self.assertEqual(strip_all_tags("[soft]本文[motion:smile]"), "本文")

    def test_python_client_spoken_prefix_never_cuts_inside_a_tag(self) -> None:
        import discord_duplex_bridge as bridge

        segment = "[soft breathy chuckle]ありがとうございます。次の文です。[motion:smile]"
        for share in np.linspace(0.01, 0.99, 49):
            out = bridge._slice_tag_safe(segment, float(share))
            self.assertIsNone(re.search(r"\[[^\]\r\n]*$|<[^>\r\n]*$", out), (share, out))
        self.assertEqual(bridge._slice_tag_safe(segment, 0.0), "")
        self.assertEqual(bridge._slice_tag_safe(segment, 1.0), segment)

        reply = bridge.ActiveReply(id="u1", text=segment)
        reply.clauses.append(bridge.ClausePlayState(parts=[segment], total_samples=1000, played_samples=430))
        prefix = bridge._spoken_prefix(reply)
        self.assertTrue(strip_all_tags(prefix).strip(), prefix)
        self.assertIsNone(re.search(r"\[[^\]\r\n]*$|<[^>\r\n]*$", prefix), prefix)


class TestMemoryText(unittest.TestCase):
    def test_prompt_labels_user_and_tofu_and_requires_explicit_subjects(self) -> None:
        prompt = build_memory_update_prompt(
            "- ご学友は猫を飼っている",
            [EvictedTurn(turn_id=1, user_text="猫の名前はモカだよ", ai_text="モカちゃんかわいいですね")],
        )
        self.assertIn("ご学友: 猫の名前はモカだよ", prompt)
        self.assertIn("トウフ: モカちゃんかわいいですね", prompt)
        self.assertIn("【ご学友が実際に発話した内容】", prompt)
        self.assertIn("【トウフが実際に発話した内容】", prompt)
        self.assertIn("主語", __import__("tofu_duplex.memory", fromlist=["MEMORY_SUMMARY_SYSTEM"]).MEMORY_SUMMARY_SYSTEM)

    def test_summary_is_compact_bullets_and_composes_into_system_prompt(self) -> None:
        cleaned = clean_memory_summary("```\n会話メモ:\n・猫の名前はモカ\n* ご学友: 週末は北海道\n- トウフは論文を読んでいる\n```")
        self.assertEqual(cleaned, "- ご学友: 週末は北海道\n- トウフは論文を読んでいる")
        composed = compose_system_with_memory("基底プロンプト", cleaned)
        self.assertIn("基底プロンプト", composed)
        self.assertIn("これまでの会話メモ", composed)
        self.assertIn(cleaned, composed)
        self.assertEqual(compose_system_with_memory("基底プロンプト", ""), "基底プロンプト")


class _FakeCfg:
    max_audio_span_tokens = 500


class ControlListenEngine:
    """Minimal control-token fake: every closed audio span chooses ACT_LISTEN."""

    def __init__(self) -> None:
        self.cfg = _FakeCfg()
        self.vocab_size = 262144
        self.reset()

    def reset(self) -> None:
        self.kv: list[int] = []
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        self.kv = self.kv[:pos]
        self.cur_pos = pos
        self.in_audio_span = False
        self.audio_span_tokens = 0

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        return [1000 + ord(ch) for ch in text]

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        return ""

    def is_eog(self, token_id: int) -> bool:
        return token_id == TURN_END

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        toks = [int(t) for t in tokens]
        self.kv.extend(toks)
        self.cur_pos = len(self.kv)
        return len(toks)

    def get_last_logits(self) -> np.ndarray:
        logits = np.full(self.vocab_size, -10.0, dtype=np.float32)
        logits[ACT_LISTEN] = 10.0
        return logits

    def open_audio_span(self, prefix_ids: Sequence[int]) -> int:
        n = self.decode_tokens(prefix_ids)
        self.in_audio_span = True
        self.audio_span_tokens = 0
        return n

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False, compute_embeddings: bool = False) -> int:
        n = int(np.asarray(pcm_f32).size // AUDIO_FRAME_SAMPLES)
        self.kv.extend([AUDIO_PAD_ID] * n)
        self.cur_pos = len(self.kv)
        self.audio_span_tokens += n
        return n

    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int:
        self.in_audio_span = False
        return self.decode_tokens(tail_ids)


class TestServerInputAGC(unittest.TestCase):
    def _receive_until(self, ws, kind: str) -> dict:
        for _ in range(30):
            msg = ws.receive_json()
            if msg.get("type") == kind:
                return msg
        raise AssertionError(f"never received {kind}")

    def test_health_and_cli_defaults(self) -> None:
        args = parse_args(["--model", "m.gguf", "--mmproj", "mm.gguf"])
        self.assertTrue(args.input_agc)
        args_off = parse_args(["--model", "m.gguf", "--mmproj", "mm.gguf", "--no-input-agc"])
        self.assertFalse(args_off.input_agc)

        from fastapi.testclient import TestClient

        app = create_app(ControlListenEngine(), tts_url=None, input_agc=False)
        with TestClient(app) as client:
            self.assertFalse(client.get("/health").json()["input_agc_enabled"])

    def test_websocket_input_is_agc_processed_before_recording_and_model_steps(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as td:
            app = create_app(
                ControlListenEngine(),
                tts_url=None,
                log_dir=td,
                input_agc=True,
                guard_cfg=GuardConfig(silence_ticks=0, max_listen_seconds=0.0),
            )
            with TestClient(app) as client:
                self.assertTrue(client.get("/health").json()["input_agc_enabled"])
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json({"type": "session.start", "pcm_format": "int16", "system_text": "固定"})
                    self._receive_until(ws, "session.ready")
                    amp = 10.0 ** (-50.0 / 20.0)
                    frame = np.full(AUDIO_FRAME_SAMPLES, amp, dtype=np.float32)
                    for _ in range(STEP_FRAMES):
                        ws.send_bytes(_pcm16_bytes(frame))
                    decision = self._receive_until(ws, "decision")
                    self.assertEqual(decision["name"], "ACT_LISTEN")
            recorded = Path(td) / "mic_conn1.wav"
            self.assertTrue(recorded.is_file(), sorted(p.name for p in Path(td).iterdir()))
            arr, sr = _read_wav_mono(recorded.read_bytes())
            self.assertEqual(sr, 16000)
            self.assertEqual(arr.size, STEP_SAMPLES)
            frames = arr.reshape(STEP_FRAMES, AUDIO_FRAME_SAMPLES)
            out_db = [_dbfs(x) for x in frames]
            self.assertAlmostEqual(_dbfs(frame), -50.0, delta=0.2)
            self.assertGreaterEqual(np.median(out_db[-2:]), -28.0)
            self.assertLessEqual(np.median(out_db[-2:]), -20.0)
            self.assertGreater(np.median(out_db[-2:]) + 50.0, 20.0)

    @unittest.skipUnless(DISCORD_MIC_WAV.is_file(), "reference Discord microphone recording is not present")
    def test_real_discord_recording_streamed_through_server_agc(self) -> None:
        from fastapi.testclient import TestClient

        source, sr = _read_wav_slice(DISCORD_MIC_WAV, 540.0, 560.0)
        self.assertEqual(sr, 16000)
        n_frames = source.size // AUDIO_FRAME_SAMPLES
        self.assertGreaterEqual(n_frames, 400)
        wire = np.clip(np.rint(source[: n_frames * AUDIO_FRAME_SAMPLES] * 32767.0), -32768, 32767).astype("<i2")

        with tempfile.TemporaryDirectory() as td:
            app = create_app(
                ControlListenEngine(),
                tts_url=None,
                log_dir=td,
                input_agc=True,
                guard_cfg=GuardConfig(silence_ticks=0, max_listen_seconds=0.0),
            )
            with TestClient(app) as client:
                self.assertTrue(client.get("/health").json()["input_agc_enabled"])
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json({"type": "session.start", "pcm_format": "int16", "system_text": "固定"})
                    self._receive_until(ws, "session.ready")
                    for idx in range(n_frames):
                        ws.send_bytes(wire[idx * AUDIO_FRAME_SAMPLES : (idx + 1) * AUDIO_FRAME_SAMPLES].tobytes())
                        if (idx + 1) % STEP_FRAMES == 0:
                            decision = self._receive_until(ws, "decision")
                            self.assertEqual(decision["name"], "ACT_LISTEN")

            recorded = Path(td) / "mic_conn1.wav"
            self.assertTrue(recorded.is_file(), sorted(p.name for p in Path(td).iterdir()))
            arr, out_sr = _read_wav_mono(recorded.read_bytes())
            self.assertEqual(out_sr, 16000)
            comparable = min(arr.size, wire.size) // AUDIO_FRAME_SAMPLES
            self.assertGreaterEqual(comparable, n_frames - 1)
            in_frames = (wire[: comparable * AUDIO_FRAME_SAMPLES].astype(np.float32) / 32768.0).reshape(comparable, AUDIO_FRAME_SAMPLES)
            out_frames = arr[: comparable * AUDIO_FRAME_SAMPLES].reshape(comparable, AUDIO_FRAME_SAMPLES)
            in_db = np.asarray([_dbfs(x) for x in in_frames])
            out_db = np.asarray([_dbfs(x) for x in out_frames])

            quiet = (in_db >= -55.0) & (in_db <= -45.0)
            self.assertGreaterEqual(int(quiet.sum()), 50)
            quiet_gain = out_db[quiet] - in_db[quiet]
            self.assertGreaterEqual(float(np.median(out_db[quiet])), -28.0)
            self.assertLessEqual(float(np.median(out_db[quiet])), -20.0)
            self.assertGreaterEqual(float(np.median(quiet_gain)), 18.0)

            silence = in_db <= -90.0
            self.assertGreaterEqual(int(silence.sum()), 100)
            silence_delta = np.abs(out_db[silence] - in_db[silence])
            self.assertLessEqual(float(np.max(silence_delta)), 0.05)
            self.assertLessEqual(float(np.max(np.abs(out_frames))), 0.92)


LATCH_ATTRS = {"playing", "speech_seen_in_span"}
ENGINE_FSM_ATTRS = {"in_audio_span", "audio_span_tokens", "cur_pos"}


def _is_session_like(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in ("session", "psess")
    return isinstance(node, ast.Attribute) and node.attr == "session"


def _is_engine_like(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "engine"
    return isinstance(node, ast.Attribute) and node.attr == "engine"


def _firewall_violations(source: str, label: str) -> list[str]:
    tree = ast.parse(source, filename=label)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if _is_session_like(node.value) and node.attr.startswith("_"):
                out.append(f"{label}:{node.lineno}: private session access .{node.attr}")
            if _is_session_like(node.value) and isinstance(node.ctx, ast.Store) and node.attr in LATCH_ATTRS:
                out.append(f"{label}:{node.lineno}: direct FSM latch write .{node.attr}")
            if _is_engine_like(node.value) and isinstance(node.ctx, ast.Store) and node.attr in ENGINE_FSM_ATTRS:
                out.append(f"{label}:{node.lineno}: direct engine FSM write .{node.attr}")
            if _is_session_like(node.value) and node.attr == "__dict__":
                out.append(f"{label}:{node.lineno}: session __dict__ access")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr", "vars"):
            if node.args and _is_session_like(node.args[0]):
                out.append(f"{label}:{node.lineno}: {node.func.id}() on session")
            for arg in node.args[1:2]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value
                    if name.startswith("_") or name in LATCH_ATTRS | ENGINE_FSM_ATTRS:
                        if node.args and (_is_session_like(node.args[0]) or _is_engine_like(node.args[0])):
                            out.append(f"{label}:{node.lineno}: {node.func.id}() with private/latch name {name!r}")
    return out


class TestFirewallAndTalkUI(unittest.TestCase):
    def test_server_and_proactive_have_zero_firewall_violations(self) -> None:
        violations: list[str] = []
        for name in ("server.py", "proactive.py"):
            path = PKG / name
            violations += _firewall_violations(path.read_text(encoding="utf-8"), str(path))
        self.assertEqual(violations, [])

    def test_firewall_checker_catches_seeded_violations(self) -> None:
        seeded = {
            "private write": "session._turn_start = 0\n",
            "latch write": "runtime.session.playing = True\n",
            "private call": "session._open_span(1)\n",
            "getattr bypass": "getattr(session, '_kv_tokens')\n",
            "engine fsm write": "engine.in_audio_span = True\n",
        }
        for label, src in seeded.items():
            self.assertTrue(_firewall_violations(src, label), label)
        self.assertEqual(_firewall_violations("session.step_audio(chunk)\nx = session.playing\n", "clean"), [])

    def test_talk_ui_javascript_parses_and_finish_reply_uses_postroll(self) -> None:
        html = (PKG / "talk_ui.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S | re.I)
        self.assertTrue(scripts)
        joined = "\n".join(scripts)
        self.assertRegex(joined, r"r\.nextTime\s*-\s*ctx\.currentTime\s*-\s*0\.08")
        self.assertRegex(joined, r'case\s+"memory\.updated"')
        node = shutil.which("node")
        self.assertIsNotNone(node, "node is required for the talk_ui.html syntax gate")
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "talk_script.js"
            target.write_text(joined, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(target)], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_talk_ui_spoken_prefix_never_cuts_inside_a_tag(self) -> None:
        html = (PKG / "talk_ui.html").read_text(encoding="utf-8")
        joined = "\n".join(re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S | re.I))
        constants = "\n".join(
            line for line in joined.splitlines()
            if line.startswith(("const TAG =", "const VOICE_TAG =", "const INCOMPLETE_TAG ="))
        )
        clean = joined[joined.index("function cleanDisplay") : joined.index("function setMotion")]
        slicing = joined[joined.index("function sliceTagSafe") : joined.index("/** The part of the reply text")]
        prefix = joined[joined.index("function spokenPrefix") : joined.index("function cancelReply")]
        segment = "[soft breathy chuckle]ありがとうございます。次の文です。[motion:smile]"
        harness = f"""
{constants}
var ctx = {{currentTime: 0}};
{clean}
{slicing}
{prefix}
const segment = {json.dumps(segment, ensure_ascii=False)};
const r = {{text: segment, clauses: [{{parts: [segment], start: 0, duration: 1000}}]}};
const partial = /(?:\\[[^\\]\\r\\n]*$|<[^>\\r\\n]*$)/;
for (let i = 1; i < 100; i++) {{
  ctx.currentTime = i * 10;
  const out = spokenPrefix(r);
  if (partial.test(out)) throw new Error(`partial tag at share ${{i / 100}}: ${{out}}`);
}}
ctx.currentTime = 430;
const heard = spokenPrefix(r);
if (!cleanDisplay(heard).trim()) throw new Error(`empty mid-playback prefix: ${{heard}}`);
if (partial.test(heard)) throw new Error(`partial tag in mid-playback prefix: ${{heard}}`);
ctx.currentTime = 1000;
if (spokenPrefix(r) !== segment) throw new Error("full playback did not restore the full segment");
"""
        node = shutil.which("node")
        self.assertIsNotNone(node, "node is required for the talk_ui.html spokenPrefix gate")
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "spoken_prefix_harness.js"
            target.write_text(harness, encoding="utf-8")
            proc = subprocess.run([node, str(target)], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
