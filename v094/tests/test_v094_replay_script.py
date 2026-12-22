"""Stdlib-unittest checks for ``v094/scripts/replay_talk_log_v094.py``.

Helpers are exercised on small synthetic fixtures (no GPU, no recorded log needed);
one smoke test replays the real v0.9.3 ``/talk`` recording when it is present.
Executable as ``python -m unittest v094.tests.test_v094_replay_script`` or directly.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # v094/
REPO = ROOT.parent  # tofu-llm/
RECORDED_DIR = REPO / "v093" / "work" / "talk_logs" / "20261221_222150"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import replay_talk_log_v094 as replay  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_SPEAK  # noqa: E402
from tofu_duplex.server import STEP_SAMPLES  # noqa: E402
from tofu_duplex.tags import prepare_speech  # noqa: E402

STEP = STEP_SAMPLES
N_STEPS = 20


def _pcm_marker_steps(markers: dict[int, float], n_steps: int = 12) -> np.ndarray:
    """Each marker step gets a distinct amplitude so its dBFS identifies it uniquely."""
    pcm = np.zeros(n_steps * STEP, dtype=np.float32)
    for k, amp in markers.items():
        pcm[k * STEP : (k + 1) * STEP] = amp
    return pcm


def _silence_pcm(n_steps: int = 16) -> np.ndarray:
    return np.zeros(n_steps * STEP, dtype=np.float32)


class TestPcmHelpers(unittest.TestCase):
    def test_step_dbfs_uses_second_half_only(self) -> None:
        pcm = np.zeros(2 * STEP, dtype=np.float32)
        # Loud ONLY in the first half of step 0 -> step_dbfs[0] must stay ~digital silence.
        pcm[: STEP // 2] = 0.5
        # Loud in the second half of step 1 -> step_dbfs[1] must be loud.
        pcm[STEP + STEP // 2 : 2 * STEP] = 0.5
        dbfs = replay.step_dbfs(pcm)
        self.assertEqual(len(dbfs), 2)
        self.assertLess(dbfs[0], -100.0)
        expected = 20.0 * np.log10(0.5)
        self.assertAlmostEqual(float(dbfs[1]), float(expected), places=3)

    def test_read_mic_wav_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "mic_conn1.wav"
            pcm = (np.random.RandomState(0).randn(16000).astype(np.float32) * 1000).astype(np.int16)
            with wave.open(str(wav_path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
            back = replay.read_mic_wav(wav_path)
            self.assertEqual(back.dtype, np.float32)
            self.assertAlmostEqual(float(back[0]), pcm[0] / 32768.0, places=6)

    def test_read_events_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "events.jsonl"
            rows = [{"type": "session.start", "rel_s": 0.0}, {"type": "decision", "rel_s": 1.5}]
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            self.assertEqual(replay.read_events(path), rows)


class TestAlignment(unittest.TestCase):
    def test_align_decisions_to_steps_matches_rms(self) -> None:
        # Distinct amplitudes -> distinct dBFS per step (pure silence would tie, as in
        # the real recording; that ambiguity is a documented replay limitation).
        pcm = _pcm_marker_steps({3: 0.5, 7: 0.25, 8: 0.125})
        dbfs = replay.step_dbfs(pcm)
        decisions = [
            {"rel_s": 14.9, "rms_dbfs": float(dbfs[3])},
            {"rel_s": 15.9, "rms_dbfs": float(dbfs[7])},
            {"rel_s": 16.1, "rms_dbfs": float(dbfs[8])},
        ]
        steps, meta = replay.align_decisions_to_steps(decisions, dbfs, 12)
        self.assertEqual(steps, [3, 7, 8])
        self.assertGreaterEqual(meta["rms_match_ratio"], 0.99)
        # Monotonicity is enforced even if rms would pull a step backwards.
        steps2, _ = replay.align_decisions_to_steps(
            [{"rel_s": 15.0, "rms_dbfs": float(dbfs[9])}, {"rel_s": 14.0, "rms_dbfs": float(dbfs[2])}],
            dbfs,
            12,
        )
        self.assertEqual(steps2, sorted(steps2))

    def test_step_mapper_interpolates_between_anchors(self) -> None:
        mapper = replay.StepMapper([10.0, 12.0], [5, 10], n_steps=30)
        self.assertEqual(mapper.step_for_rel_s(10.0), 5)
        self.assertEqual(mapper.step_for_rel_s(12.0), 10)
        mid = mapper.step_for_rel_s(11.0)
        self.assertTrue(5 <= mid <= 10)
        # Outside the anchor range it extrapolates at 240 ms per step.
        self.assertEqual(mapper.step_for_rel_s(14.0), 10 + round(2.0 / replay.STEP_SECONDS))


class TestBaselineStats(unittest.TestCase):
    def _events(self) -> list[dict]:
        spoken, instr = prepare_speech("こんにちは", motions=(), instructions=None, keep_voice_tags=True)
        return [
            {"type": "session.start", "rel_s": 0.0},
            {"type": "reply.start", "rel_s": 1.0, "utterance_id": 1},
            {"type": "reply.done", "rel_s": 2.0, "utterance_id": 1},
            {"type": "reply.start", "rel_s": 5.0, "utterance_id": 2},
            {"type": "reply.done", "rel_s": 6.0, "utterance_id": 2, "interrupted": True},
            {"type": "yield", "rel_s": 6.0, "utterance_id": 2, "reason": "in_gen_barge_in"},
            {"type": "client.metric", "rel_s": 1.5, "ttfa_ms": 300},
            {"type": "client.metric", "rel_s": 5.5, "ttfa_ms": 700},
            {
                "type": "decision",
                "rel_s": 3.0,
                "name": "ACT_SPEAK",
                "decision": ACT_SPEAK,
                "guard": "silence",
                "playing": False,
                "guard_state": {"heard": True, "quiet_run": 12, "silent_ticks": 12, "voiced_ticks": 0},
            },
            {
                "type": "decision",
                "rel_s": 3.1,
                "name": "ACT_IDLE",
                "decision": ACT_IDLE,
                "guard": "playing_silence",
                "playing": True,
                "guard_state": {"heard": False, "quiet_run": 4, "silent_ticks": 0, "voiced_ticks": 0},
            },
            {"type": "tts", "rel_s": 1.2, "speed": 1.05, "cache_hit": False, "status": "ok", "elapsed_ms": 100, "spoken_text": spoken, "instructions": instr or ""},
            {"type": "tts", "rel_s": 1.4, "speed": 1.05, "cache_hit": True, "status": "ok", "elapsed_ms": 50, "spoken_text": spoken, "instructions": instr or ""},
            {"type": "tts", "rel_s": 5.2, "speed": 1.05, "cache_hit": False, "status": "ok", "elapsed_ms": 120, "spoken_text": spoken, "instructions": instr or ""},
        ]

    def test_baseline_stats_counts(self) -> None:
        stats = replay.baseline_stats(self._events())
        self.assertEqual(stats["turns"]["reply_start"], 2)
        self.assertEqual(stats["turns"]["reply_done_interrupted"], 1)
        self.assertEqual(stats["turns"]["yields"], 1)
        self.assertEqual(stats["ttfa"]["count"], 2)
        self.assertEqual(stats["ttfa"]["min_ms"], 300)
        self.assertEqual(stats["ttfa"]["max_ms"], 700)
        self.assertEqual(stats["ttfa"]["median_ms"], 500)
        self.assertEqual(stats["ttfa"]["under_500ms"], 1)
        self.assertEqual(stats["ttfa"]["under_1000ms"], 2)
        sil = stats["guard_fallbacks"]["silence"]
        self.assertEqual(sil["count"], 1)
        self.assertEqual(sil["turns"][0]["silent_ticks"], 12)
        self.assertEqual(sil["turns"][0]["silent_ms_at_trigger"], 12 * replay.GUARD_TICK_MS)
        self.assertEqual(stats["guard_fallbacks"]["playing_silence"]["count"], 1)
        self.assertEqual(stats["tts"]["requests"], 3)
        self.assertEqual(stats["tts"]["cache_hit"], 1)
        self.assertAlmostEqual(stats["tts"]["cache_hit_ratio"], 1.0 / 3.0)


class TestStepPlan(unittest.TestCase):
    def test_gen_window_starts_after_speak_step(self) -> None:
        events = [
            {"type": "session.start", "rel_s": 0.0},
            {"type": "decision", "rel_s": 10.0, "name": "ACT_SPEAK", "decision": ACT_SPEAK, "playing": False},
            {"type": "reply.start", "rel_s": 10.01, "utterance_id": 1},
            {"type": "reply.done", "rel_s": 11.0, "utterance_id": 1},
            {"type": "playback.stopped", "rel_s": 12.0, "playback_id": "u1", "triggeredByYield": False},
            {"type": "listening.resumed", "rel_s": 12.01, "carryover_tokens": 0},
        ]
        decisions = [e for e in events if e.get("type") == "decision"]
        decision_steps = [5]
        mapper = replay.StepMapper([10.0], [5], n_steps=N_STEPS)
        modes, pre, post_drop, info = replay.build_step_plan(events, decision_steps, N_STEPS, mapper)
        # SPEAK anchored at step 5 -> generation covers steps 6..9 (0.99 s ~ 4 steps),
        # pause lands on the first post-gen step.
        self.assertEqual(modes[5], "listening")
        self.assertEqual(modes[6], "gen")
        self.assertEqual(modes[9], "gen")
        self.assertEqual(modes[10], "listening")
        self.assertIn("reset", pre.get(6, []))
        self.assertIn("pause", pre.get(10, []))
        spans = info["gen_spans"]
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["start_step"], 6)
        self.assertEqual(spans[0]["end_step"], 10)


class TestTtsCacheSim(unittest.TestCase):
    def _events(self) -> list[dict]:
        spoken1, instr1 = prepare_speech("こんにちは", motions=(), instructions=None, keep_voice_tags=True)
        spoken2, instr2 = prepare_speech("元気ですか", motions=(), instructions=None, keep_voice_tags=True)
        return [
            {"type": "reply.start", "rel_s": 10.0, "utterance_id": 1},
            {"type": "clause", "rel_s": 10.1, "index": 0, "text": "こんにちは", "utterance_id": 1},
            {"type": "clause", "rel_s": 10.4, "index": 1, "text": "元気ですか", "utterance_id": 1},
            {"type": "tts", "rel_s": 10.2, "speed": 1.05, "cache_hit": False, "status": "ok", "elapsed_ms": 200, "spoken_text": spoken1, "instructions": instr1 or ""},
            {"type": "tts", "rel_s": 10.5, "speed": 1.05, "cache_hit": False, "status": "ok", "elapsed_ms": 200, "spoken_text": spoken2, "instructions": instr2 or ""},
        ]

    def test_old_v093_prefetch_misses_new_v094_hits(self) -> None:
        events = self._events()
        old = replay.simulate_tts_cache(
            events,
            speed_decimals=replay.V093_SPEED_DECIMALS,
            prefetch_speed=replay.V093_TTS_DEFAULT_SPEED,
            first_clause_steps=replay.V093_FIRST_CLAUSE_STEPS,
            default_steps=replay.V093_DEFAULT_STEPS,
        )
        new = replay.simulate_tts_cache(
            events,
            speed_decimals=replay.V094_SPEED_DECIMALS,
            prefetch_speed="client",
            first_clause_steps=replay.V094_FIRST_CLAUSE_STEPS,
            default_steps=replay.V094_DEFAULT_STEPS,
        )
        # v0.9.3: prefetch used server default speed 1.0 while the client asked 1.05 -> 0 hits.
        self.assertEqual(old["hits"], 0)
        self.assertEqual(old["reasons"].get("cold_miss"), 2)
        # v0.9.4: prefetch uses the client-synced speed -> first clause hits the prefetch.
        self.assertGreaterEqual(new["hits"], 1)
        self.assertGreater(new["hits"], old["hits"])
        self.assertEqual(new["hits_first_clause"], 1)


class TestGuardReplaySynthetic(unittest.TestCase):
    def test_silence_trigger_steps_follow_tick_scale(self) -> None:
        pcm = _silence_pcm(16)
        mapper = replay.StepMapper([], [], n_steps=16)
        r2 = replay.replay_guard(pcm, [], [], mapper, tick_scale=2, silence_ticks=6)
        r1 = replay.replay_guard(pcm, [], [], mapper, tick_scale=1, silence_ticks=6)
        # ticks(6) = 12 silent decides for ts=2 (step 11), 6 for ts=1 (step 5).
        self.assertEqual(r2["effective_silence_threshold_ms"], 12 * replay.GUARD_TICK_MS)
        self.assertEqual(r1["effective_silence_threshold_ms"], 6 * replay.GUARD_TICK_MS)
        self.assertEqual(r2["heard_threshold_ms"], 4 * replay.GUARD_TICK_MS)
        self.assertEqual(r1["heard_threshold_ms"], 2 * replay.GUARD_TICK_MS)
        t2 = [t["step"] for t in r2["silence_triggers"]]
        t1 = [t["step"] for t in r1["silence_triggers"]]
        self.assertEqual(t2, [11])
        self.assertEqual(t1, [5])
        # v0.9.4 threshold is exactly half the v0.9.3 wall-clock value.
        self.assertGreater(r2["effective_silence_threshold_ms"], r1["effective_silence_threshold_ms"])


class TestRecordedLogSmoke(unittest.TestCase):
    @unittest.skipUnless(
        (RECORDED_DIR / "events.jsonl").exists() and (RECORDED_DIR / "mic_conn1.wav").exists(),
        "recorded v0.9.3 /talk log not present",
    )
    def test_recorded_v093_session_replay(self) -> None:
        report = replay.build_report(RECORDED_DIR)
        base = report["recorded_baseline"]
        self.assertEqual(base["turns"]["reply_start"], 21)
        self.assertEqual(base["guard_fallbacks"]["silence"]["count"], 4)
        self.assertEqual(base["tts"]["cache_hit_ratio"], 0.0)
        guard = report["guard_replay"]
        t2 = guard["tick_scale_2_v093_bug"]
        t1 = guard["tick_scale_1_v094_fix"]
        # The v0.9.4 fix halves every wall-clock guard threshold.
        self.assertGreater(t2["effective_silence_threshold_ms"], t1["effective_silence_threshold_ms"])
        self.assertGreater(t2["heard_threshold_ms"], t1["heard_threshold_ms"])
        # And the fixed guard fires the silence fallback earlier on the same PCM.
        self.assertLess(t1["silence_trigger_count"], t2["silence_trigger_count"] + 10)
        self.assertGreater(t1["heard_onset_delay"]["median_ms"], 0)
        self.assertLess(t1["heard_onset_delay"]["median_ms"], t2["heard_onset_delay"]["median_ms"])
        tts = report["tts_cache_simulation"]
        self.assertGreater(tts["new_v094"]["hits"], tts["old_v093"]["hits"])
        # Report must carry the offline-replay disclaimer (not an end-to-end re-run).
        self.assertIn("offline", report["note"].lower())
        self.assertIn("not an end-to-end", report["note"].lower())

    def test_main_writes_report_without_wav(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in"
            inp.mkdir()
            (inp / "events.jsonl").write_text(
                json.dumps({"type": "session.start", "rel_s": 0.0}) + "\n", encoding="utf-8"
            )
            out = Path(td) / "out" / "report.json"
            rc = replay.main(["--input-dir", str(inp), "--out", str(out)])
            self.assertEqual(rc, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("guard_replay", report)
            self.assertIn("tts_cache_simulation", report)
            self.assertTrue(report["guard_replay"]["skipped"])


if __name__ == "__main__":
    unittest.main()
