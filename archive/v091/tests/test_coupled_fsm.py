"""Model check of the coupled state space: the server's step handler + `DuplexSession`.

`test_fsm_invariants.py` checks `DuplexSession` alone against a reference model. The server wraps it
(PCM cutting, playback messages, the listening-span cap, event log), so a bug that lives only in the
combination is invisible to the single-machine check; this one drives the real WebSocket handler.

The model alone decides to speak, wait, stop or listen (`v091/AGENTS.md` rule 4): loudness and the length
of a quiet stretch decide nothing. So the tick kinds below only change the audio on the wire (`V` a loud
tone, `Q` digital silence) and every expectation is derived from the probe answers (`L`ISTEN, `I`DLE,
`S`PEAK, `Y`IELD) and the playback messages. Oracle: nothing here reads a private member or re-implements
the server; every tick is judged from the wire, the `events.jsonl` record, the public session attributes and
the KV (the strict fake remembers the PCM behind every audio slot).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import pcm_tick  # noqa: E402
from test_server_runtime import FRAMES_PER_STEP, _ServerEngine, _bytes, _until  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
)
from tofu_duplex.server import STEP_SAMPLES, create_app  # noqa: E402
from tofu_duplex.session import SessionConfig  # noqa: E402

LOOKBACK = SessionConfig().idle_lookback_frames
ACTS = {"L": ACT_LISTEN, "I": ACT_IDLE, "S": ACT_SPEAK, "Y": ACT_YIELD}
SILENCE = _bytes(np.zeros(STEP_SAMPLES, dtype=np.float32))


@dataclass(frozen=True)
class Snap:
    """What a tick may change, read from public state and from the KV."""

    playing: bool
    latched: bool
    frames: int  # audio frames of the live span
    history: int


class Rig:
    """One WebSocket connection to the real server over the strict fake engine."""

    def __init__(self, tmp_path: Path | None, onset: int = 1, **session: object) -> None:
        self.engine = _ServerEngine()
        self.app = create_app(
            self.engine,
            session_cfg=SessionConfig(temperature=0.0, speech_onset_confirm_ticks=onset, **session),
            log_dir=tmp_path,
        )
        self.onset = onset
        self.log = None if tmp_path is None else Path(tmp_path) / "events.jsonl"
        self._log_pos = 0
        self.all_events: list[dict] = []
        self.counter = 0
        self.path: list[str] = []
        self.followup = False  # the next listening tick follows a YIELD stop (probe may only say L or S)
        self.play_run = 0  # non-idle decisions in a row during this playback
        self.yielded = False  # a YIELD came out during this playback
        self.run_has_yield = False

    def __enter__(self) -> "Rig":
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.ws = self.client.websocket_connect("/v1/duplex")
        self.ws.__enter__()
        self.session = self.app.state.runtime.session
        return self

    def __exit__(self, *exc: object) -> None:
        self.ws.__exit__(*exc)
        self.client.__exit__(*exc)

    # -- observation -----------------------------------------------------------------------------
    def snap(self) -> Snap:
        return Snap(
            self.session.playing,
            self.session.speech_seen_in_span,
            len(self.engine.audio_blocks()[-1]),
            len(self.session.history),
        )

    def events(self) -> list[dict]:
        """Records the server wrote since the last call."""
        if self.log is None:
            return []
        text = self.log.read_text(encoding="utf-8")
        chunk, self._log_pos = text[self._log_pos :], len(text)
        fresh = [json.loads(line) for line in chunk.splitlines() if line]
        self.all_events += fresh
        return fresh

    def fail(self, what: str) -> None:
        raise AssertionError(f"{what}\n  path: {' '.join(self.path)}")

    # -- actions ---------------------------------------------------------------------------------
    def tick(self, kind: str, probe: str) -> tuple[dict, Snap, Snap]:
        """Feed one 240 ms step whose probe answer is scripted; judge it; return the message and both states."""
        self.path.append(kind + probe)
        before = self.snap()
        self.counter += 1
        self.engine.say("はい。")
        self.engine.decisions.append(ACTS[probe])
        self.ws.send_bytes(_bytes(pcm_tick(self.counter, FRAMES_PER_STEP)) if kind == "V" else SILENCE)
        msg = _until(self.ws, "decision")
        replied = msg["decision"] == ACT_SPEAK and not before.playing
        if replied:
            _until(self.ws, "reply.done")
        self.engine.generation.clear()
        after = self.snap()
        self._judge_tick(probe, msg, before, after, replied)
        self.followup = False
        if before.playing:
            if msg["decision"] == ACT_IDLE:
                self.play_run, self.run_has_yield = 0, False
            else:
                self.play_run += 1
                self.run_has_yield |= msg["decision"] == ACT_YIELD
            self.yielded |= msg["decision"] == ACT_YIELD
        elif replied:
            self.play_run, self.yielded, self.run_has_yield = 0, False, False
        return msg, before, after

    def stop(self, by_yield: bool = False, truncate: bool = False) -> dict:
        """The client ends the playback; judge the boundary against the ticks that preceded it."""
        self.path.append("stop_yield" if by_yield else "stop")
        assert self.session.playing, "stop without a playback"
        self.ws.send_json(
            {"type": "playback.stopped", "spokenPrefix": "は" if truncate else "はい。", "triggeredByYield": by_yield}
        )
        resumed = _until(self.ws, "listening.resumed")
        carried = resumed["carryover_tokens"]
        carry_expected = by_yield or self.play_run > 0
        latched_expected = by_yield or (self.play_run > 0 and (self.play_run >= self.onset or self.run_has_yield))
        if (carried > 0) is not carry_expected:
            self.fail(f"B3: carryover_tokens={carried} but by_yield={by_yield} play_run={self.play_run}")
        if self.session.listening_pcm().size != carried * AUDIO_FRAME_SAMPLES:
            self.fail(f"B3: listening span holds {self.session.listening_pcm().size} samples for {carried} carried frames")
        if self.session.speech_seen_in_span is not latched_expected:
            self.fail(f"B3: latched={self.session.speech_seen_in_span}, expected {latched_expected} (play_run={self.play_run})")
        self._judge_kv()
        for record in self.events():
            if record["type"] == "listening.resumed":
                if record["carryover_tokens"] != carried or record["speech_carried"] is not latched_expected:
                    self.fail(f"B8: listening.resumed event {record} disagrees with the wire")
        self.followup = by_yield
        self.play_run, self.yielded, self.run_has_yield = 0, False, False
        return resumed

    # -- invariants ------------------------------------------------------------------------------
    def _judge_kv(self) -> None:
        engine = self.engine
        if engine.violations or engine.literal_pad_decodes:
            self.fail(f"KV violated the strict fake: {engine.violations} pad={engine.literal_pad_decodes}")
        if self.session.trace_tokens() != engine.expected_trace():
            self.fail("KV: the session's mirror diverged from the engine")
        raw_audio_turns = sum(1 for turn in self.session.history if turn.user_text is None)
        if len(engine.audio_blocks()) != raw_audio_turns + 1:
            self.fail(f"KV: {len(engine.audio_blocks())} audio blocks for {raw_audio_turns} audio turns")

    def _judge_tick(self, probe: str, msg: dict, before: Snap, after: Snap, replied: bool) -> None:
        self._judge_kv()
        if "guard" in msg or "fallback_speak" in msg:
            self.fail(f"the wire still carries a guard or timer field: {msg}")
        if before.playing:
            if msg["dropped_idle"] or msg["decision"] == ACT_SPEAK:
                self.fail(f"playing tick reported a listening-only outcome: {msg}")
        else:
            # Only the model's own answers end or drop a span: SPEAK answers, IDLE drops what was never speech.
            if (msg["decision"] == ACT_SPEAK) is not (probe == "S"):
                self.fail(f"a reply did not follow the probe's SPEAK exactly: probe={probe} {msg}")
            if msg["dropped_idle"] is not (probe == "I" and not before.latched):
                self.fail(f"drop mismatch: probe={probe} latched_before={before.latched} {msg}")
            if msg["dropped_idle"] and after.frames > LOOKBACK:
                self.fail(f"B1: a dropped span keeps {after.frames} frames (lookback {LOOKBACK})")
            if before.latched and not replied:
                if not after.latched:
                    self.fail("P0-4: speech the session had latched was unlatched without a reply")
                if after.frames != before.frames + FRAMES_PER_STEP:
                    self.fail(f"P0-4: latched audio was rewound ({before.frames} -> {after.frames} frames)")
            if not msg["dropped_idle"] and not replied and after.frames != before.frames + FRAMES_PER_STEP:
                self.fail(f"KV: a kept tick must add one step of audio ({before.frames} -> {after.frames})")
            if replied and not after.playing:
                self.fail("a SPEAK in listening must end with the reply playing")
        for record in self.events():
            if record["type"] != "decision":
                continue
            if record["dropped_idle"] != msg["dropped_idle"] or record["raw_decision"] != msg["raw_decision"]:
                self.fail(f"B8: decision event {record} disagrees with the wire {msg}")
            if record["dropped_idle"] and record["audio_tokens"] > LOOKBACK:
                self.fail(f"B1: the event reports {record['audio_tokens']} audio tokens after a drop")


# ---------------------------------------------------------------------------
# Exhaustive: every short tick sequence, shortest first, from a fresh connection
# ---------------------------------------------------------------------------

LISTEN_TICKS = ("VL", "VS", "QL", "QI", "QS")
PLAY_TICKS = ("VL", "VY", "QI")


def _run(rig: Rig, ticks: tuple[str, ...]) -> None:
    for t in ticks:
        rig.tick(t[0], t[1])
        if rig.session.playing:
            return


@pytest.mark.parametrize("onset", (1, 2))
def test_every_short_listening_sequence_keeps_the_server_and_session_consistent(onset: int) -> None:
    """BFS by depth over listening ticks: P0-4 non-drop, no timer, strict KV, every tick."""
    for depth in range(1, 5):
        for ticks in product(LISTEN_TICKS, repeat=depth):
            with Rig(None, onset) as rig:
                _run(rig, ticks)


@pytest.mark.parametrize("onset", (1, 2))
def test_every_short_playback_boundary_obeys_the_carryover_rules(onset: int) -> None:
    """Reply, up to 3 playback ticks, a stop (plain or after a YIELD), then up to 2 listening ticks."""
    follow_ups = [after for depth in (0, 1, 2) for after in product(("VL", "QL", "QI"), repeat=depth)]
    for depth in range(0, 4):
        for ticks in product(PLAY_TICKS, repeat=depth):
            for stop_by_yield in (False, True):
                for after in follow_ups:
                    with Rig(None, onset) as rig:
                        rig.tick("V", "S")
                        for t in ticks:
                            rig.tick(t[0], t[1])
                        if stop_by_yield and not rig.yielded:
                            continue
                        rig.stop(by_yield=stop_by_yield)
                        for t in after:
                            # The probe cannot answer IDLE to the first tick after a YIELD stop.
                            rig.tick(t[0], "L" if rig.followup and t[1] == "I" else t[1])
                            if rig.session.playing:
                                break


# ---------------------------------------------------------------------------
# Deterministic random walks over the whole connection life
# ---------------------------------------------------------------------------


def _walk(rig: Rig, rng: np.random.Generator, steps: int) -> set[str]:
    taken: set[str] = set()
    for _ in range(steps):
        if rig.session.playing:
            if rng.random() < 0.25:
                by_yield = rig.yielded and bool(rng.random() < 0.7)
                rig.stop(by_yield=by_yield, truncate=bool(rng.random() < 0.4))
                taken.add("stop_yield" if by_yield else "stop")
                continue
            kind = "V" if rng.random() < 0.6 else "Q"
            probe = "LIY"[int(rng.integers(3))]
        else:
            kind = "V" if rng.random() < 0.55 else "Q"
            probe = ("LS" if rig.followup else "LIS")[int(rng.integers(2 if rig.followup else 3))]
        rig.tick(kind, probe)
        taken.add(kind + probe)
    return taken


@pytest.mark.parametrize("onset", (1, 2, 3))
@pytest.mark.parametrize("seed", range(4))
def test_random_walk_through_replies_playbacks_and_barge_ins(tmp_path: Path, seed: int, onset: int) -> None:
    rng = np.random.default_rng([seed, onset])
    with Rig(tmp_path, onset) as rig:
        taken = _walk(rig, rng, 140)
    assert {"stop"} <= taken and any(t.endswith("S") for t in taken)
    assert any(t.endswith("Y") for t in taken)
    assert rig.session.history, "a walk this long must have produced replies"


# ---------------------------------------------------------------------------
# The model decides, not the volume and not the clock
# ---------------------------------------------------------------------------


def _decision_trace(kinds: str, probes: str, onset: int) -> list[tuple]:
    out: list[tuple] = []
    with Rig(None, onset) as rig:
        for k, p in zip(kinds, probes, strict=True):
            if rig.session.playing and p == "S":
                p = "L"
            msg, before, after = rig.tick(k, p)
            out.append((msg["name"], msg["raw_decision"], msg["dropped_idle"], before.playing, after.playing, after.latched, after.frames, after.history))
            if rig.session.playing and len(out) % 5 == 0:
                rig.stop()
    return out


@pytest.mark.parametrize("seed", range(6))
def test_the_same_probe_answers_give_the_same_behaviour_at_any_volume(seed: int) -> None:
    """The wire, the latches, the KV and the history depend on the answers only, not on how loud the audio is."""
    rng = np.random.default_rng(900 + seed)
    probes = "".join("LIS"[int(i)] for i in rng.integers(3, size=30))
    onset = 1 + seed % 2
    loud = _decision_trace("V" * 30, probes, onset)
    quiet = _decision_trace("Q" * 30, probes, onset)
    mixed = _decision_trace("".join("VQ"[int(i)] for i in rng.integers(2, size=30)), probes, onset)
    assert loud == quiet == mixed


@pytest.mark.parametrize("quiet_ticks", (3, 10, 40, 80))
@pytest.mark.parametrize("kind", ("V", "Q"))
def test_no_run_of_idle_or_listen_answers_ever_starts_a_reply(quiet_ticks: int, kind: str) -> None:
    with Rig(None, 1) as rig:
        rig.tick("V", "L")
        assert rig.session.speech_seen_in_span
        for probe in ("I", "L"):  # 160 ticks stay under the 45 s listening cap, which has its own tests
            for _ in range(quiet_ticks):
                msg, _b, after = rig.tick(kind, probe)
                assert msg["decision"] == ACT_LISTEN and not after.playing and after.latched
        _msg, _b, after = rig.tick(kind, "S")
        assert after.playing and after.history == 1  # only now


# ---------------------------------------------------------------------------
# Named regressions (code_audit.md B1, B3, B6, B8)
# ---------------------------------------------------------------------------


def test_b1_idle_before_speech_rewinds_the_span_instead_of_piling_silence_up(tmp_path: Path) -> None:
    """The log showed 18 -> 24 -> 30 -> 36 audio tokens: every idle tick kept its silence as raw audio."""
    with Rig(tmp_path) as rig:
        sizes = []
        for _ in range(10):
            msg, _before, after = rig.tick("Q", "I")
            assert msg["dropped_idle"] is True
            sizes.append(after.frames)
        assert max(sizes) <= LOOKBACK and rig.session.speech_seen_in_span is False
        decisions = [e for e in rig.all_events if e["type"] == "decision"]
        assert [e["dropped_idle"] for e in decisions] == [True] * 10


def test_a_listen_answer_to_digital_silence_is_obeyed_because_the_model_said_it() -> None:
    """No front gate second-guesses the probe: LISTEN on silence is a LISTEN (and a latch with onset 1)."""
    with Rig(None, 1) as rig:
        first, _b, after_first = rig.tick("Q", "L")
        second, _b, after_second = rig.tick("Q", "L")
        assert first["name"] == second["name"] == "ACT_LISTEN" and not first["dropped_idle"] and not second["dropped_idle"]
        assert after_first.latched and after_second.latched


@pytest.mark.parametrize("onset", (1, 2))
def test_b6_p0_4_a_latched_utterance_survives_the_silence_that_follows_it(onset: int) -> None:
    """One voiced tick that the probe latched must not be rewound by silent ticks, whatever the probe says."""
    with Rig(None, onset) as rig:
        for _ in range(onset):
            rig.tick("V", "L")
        assert rig.session.speech_seen_in_span is True
        voiced_frames = rig.snap().frames
        for i in range(4):
            msg, _before, after = rig.tick("Q", "LI"[i % 2])
            assert msg["dropped_idle"] is False
            assert after.latched and after.frames == voiced_frames + (i + 1) * FRAMES_PER_STEP


def test_b6_p0_4_speech_latched_by_a_yield_survives_the_silence_that_follows_it() -> None:
    with Rig(None, 1) as rig:
        rig.tick("V", "S")
        rig.tick("V", "Y")
        rig.stop(by_yield=True)
        assert rig.session.speech_seen_in_span is True
        for _ in range(4):
            _msg, _before, after = rig.tick("Q", "L")
            assert after.latched


def test_b6_p0_4_speech_carried_over_the_end_of_playback_survives_the_silence_that_follows() -> None:
    with Rig(None, 1) as rig:
        rig.tick("V", "S")
        rig.tick("V", "L")  # one voiced tick: confirmed with onset 1, still running at the stop
        rig.stop()
        assert rig.session.speech_seen_in_span is True
        for _ in range(4):
            _msg, _before, after = rig.tick("Q", "I")
            assert after.latched


B3_SEQUENCES = ("", "VL", "QL", "VLQI", "VLVL", "VLVLQI", "VLVLVL", "VLQIVL", "VLVLQIVL", "VY", "VLVY")


@pytest.mark.parametrize("onset", (1, 2, 3))
@pytest.mark.parametrize(
    "ticks,by_yield",
    [(t, y) for t in B3_SEQUENCES for y in (False, True) if not y or "Y" in t],  # a client stops by yield after a YIELD
)
def test_b3_carryover_matches_the_run_still_in_progress(onset: int, ticks: str, by_yield: bool) -> None:
    with Rig(None, onset) as rig:
        rig.tick("V", "S")
        for i in range(0, len(ticks), 2):
            rig.tick(ticks[i], ticks[i + 1])
        rig.stop(by_yield=by_yield)  # judged inside: carry, latch, listening PCM and log all agree


@pytest.mark.parametrize("onset", (1, 2))
def test_b3_a_continuing_utterance_is_a_normal_listen_right_after_the_boundary(onset: int) -> None:
    with Rig(None, onset) as rig:
        rig.tick("V", "S")
        for _ in range(onset):
            rig.tick("V", "L")
        rig.stop()
        for _ in range(3):
            msg, _before, after = rig.tick("V", "L")
            assert msg["name"] == "ACT_LISTEN"
        assert after.latched


def test_b3_an_ended_backchannel_leaves_nothing_behind() -> None:
    with Rig(None, 2) as rig:
        rig.tick("V", "S")
        rig.tick("V", "L")
        rig.tick("V", "L")
        rig.tick("Q", "I")
        rig.stop()
        assert rig.session.listening_pcm().size == 0 and rig.session.speech_seen_in_span is False
        # A lone blip afterwards starts nothing either (its run is 1 < onset).
        rig.tick("V", "L")
        assert rig.session.speech_seen_in_span is False


def test_b8_decisions_and_the_playback_boundary_are_recorded(tmp_path: Path) -> None:
    with Rig(tmp_path, 1) as rig:
        rig.tick("V", "L")
        rig.tick("V", "S")
        rig.tick("Q", "I")
        rig.stop()
        records = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        decisions = [r for r in records if r["type"] == "decision"]
        assert all({"dropped_idle", "raw_decision", "rms_dbfs", "audio_tokens"} <= set(r) for r in decisions)
        assert not any({"muted", "speak_held", "guard", "guard_state"} & set(r) for r in decisions)
        types = [r["type"] for r in records]
        assert types.index("playback.stopped") < types.index("listening.resumed")
        resumed = records[types.index("listening.resumed")]
        assert set(resumed) >= {"carryover_tokens", "speech_carried"}
