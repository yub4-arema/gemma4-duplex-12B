"""Offline deterministic replay harness for the recorded v0.9.3 ``/talk`` session (v0.9.4 verification).

Reads the REAL recording in ``v093/work/talk_logs/20261221_222150`` (``events.jsonl`` +
``mic_conn1.wav``) and reports, with no GPU and no synthesis:

1. recorded baseline stats (turn/reply counts, ``client.metric`` TTFA distribution,
   ``guard == "silence"`` fallback turns, ``/v1/tts`` ``cache_hit`` ratio),
2. a ``ListeningGuard`` A/B replay of the recorded 16 kHz PCM under ``tick_scale=2``
   (the v0.9.3 bug: every wall-clock guard threshold doubled) vs ``tick_scale=1``
   (the v0.9.4 fix), and
3. a TTS cache-key simulation of the logged ``/v1/tts`` requests under the old
   (server ``tts_default_speed`` prefetch + ``round(speed, 3)`` key) vs new
   (``client.config`` synced speed + ``round(speed, 2)`` key) behaviour.

This is an offline replay on recorded data — NOT an end-to-end GPU re-run. The probe
(``OptionCProbe``) and the session FSM are not re-executed: guard span lifecycle
(span drops, reply/playback boundaries, ``playing`` windows) is taken from the v0.9.3
recording, so the per-window deltas below are the deterministic quantity; downstream
probe decisions would shift under v0.9.4 and are not re-simulated.

Usage::

    PYTHONPATH=v094\\src .venv\\Scripts\\python.exe v094\\scripts\\replay_talk_log_v094.py \
        --out v094\\work\\replay_report.json
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import wave
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # v094/
REPO = ROOT.parent  # tofu-llm/
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tofu_duplex.protocol import CONTROL_NAMES  # noqa: E402
from tofu_duplex.server import (  # noqa: E402
    STEP_SAMPLES,
    GuardConfig,
    ListeningGuard,
)
from tofu_duplex.tags import prepare_speech  # noqa: E402

STEP_SECONDS = STEP_SAMPLES / 16000.0  # 0.24 s per full step
GUARD_TICK_MS = int(round(STEP_SECONDS * 1000))  # 240
DEFAULT_INPUT_DIR = REPO / "v093" / "work" / "talk_logs" / "20261221_222150"
DEFAULT_WAV_NAME = "mic_conn1.wav"
DEFAULT_OUT = ROOT / "work" / "replay_report.json"
TTS_CACHE_TTL_S = 30.0
# v0.9.3 /talk launcher never passed --tts-default-speed, so the argparse default (1.0)
# was the prefetch speed while the talk_ui.html slider requested 1.05 -> 0/46 hits.
V093_TTS_DEFAULT_SPEED = 1.0
V093_SPEED_DECIMALS = 3
V093_FIRST_CLAUSE_STEPS = 2
V093_DEFAULT_STEPS = 4
V094_SPEED_DECIMALS = 2
V094_FIRST_CLAUSE_STEPS = 4
V094_DEFAULT_STEPS = 4


def read_events(events_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def read_mic_wav(wav_path: Path) -> np.ndarray:
    """Read the recorder's 16 kHz mono int16 ``mic_conn<N>.wav`` as float32 in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"unexpected wav format: {w.getparams()}")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def step_dbfs(pcm: np.ndarray, step_samples: int = STEP_SAMPLES) -> np.ndarray:
    """Per-full-step dBFS of the *second* 120 ms half — the quantity ``decision.rms_dbfs`` logs."""
    half = step_samples // 2
    n = pcm.size // step_samples
    out = np.empty(n, dtype=np.float64)
    for k in range(n):
        seg = pcm[k * step_samples + half : (k + 1) * step_samples].astype(np.float64)
        out[k] = 20.0 * math.log10(math.sqrt(float(np.mean(seg * seg))) + 1e-12)
    return out


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def baseline_stats(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Part 1: stats computed strictly from the recorded ``events.jsonl``."""
    decisions = [e for e in events if e.get("type") == "decision"]
    replies_start = [e for e in events if e.get("type") == "reply.start"]
    replies_done = [e for e in events if e.get("type") == "reply.done"]
    yields = [e for e in events if e.get("type") == "yield"]
    metrics = [
        float(e["ttfa_ms"])
        for e in events
        if e.get("type") == "client.metric" and isinstance(e.get("ttfa_ms"), (int, float))
    ]
    silence_guards = [
        e
        for e in decisions
        if e.get("guard") == "silence" and not e.get("playing")
    ]
    playing_silence = [e for e in decisions if e.get("guard") == "playing_silence"]
    span_caps = [e for e in decisions if e.get("guard") == "span_cap"]
    tts_events = [e for e in events if e.get("type") == "tts"]
    tts_hits = [e for e in tts_events if e.get("cache_hit")]

    ttfa_sorted = sorted(metrics)
    ttfa_stats: dict[str, Any] = {"count": len(ttfa_sorted)}
    if ttfa_sorted:
        ttfa_stats.update(
            {
                "min_ms": ttfa_sorted[0],
                "median_ms": _median(ttfa_sorted),
                "max_ms": ttfa_sorted[-1],
                "under_500ms": sum(1 for v in ttfa_sorted if v < 500.0),
                "under_1000ms": sum(1 for v in ttfa_sorted if v < 1000.0),
                "all_ms": ttfa_sorted,
            }
        )

    silence_turns = []
    for e in silence_guards:
        gs = e.get("guard_state") or {}
        silence_turns.append(
            {
                "rel_s": e.get("rel_s"),
                "forced_decision": CONTROL_NAMES.get(e.get("decision"), str(e.get("decision"))),
                "raw_decision": CONTROL_NAMES.get(e.get("raw_decision"), str(e.get("raw_decision"))),
                "silent_ticks": gs.get("silent_ticks"),
                "silent_ms_at_trigger": (gs.get("silent_ticks") or 0) * GUARD_TICK_MS,
                "heard": gs.get("heard"),
                "voiced_ticks": gs.get("voiced_ticks"),
                "quiet_run": gs.get("quiet_run"),
            }
        )

    return {
        "events_total": len(events),
        "decisions_total": len(decisions),
        "turns": {
            "reply_start": len(replies_start),
            "reply_done": len(replies_done),
            "reply_done_interrupted": sum(1 for e in replies_done if e.get("interrupted")),
            "yields": len(yields),
            "yield_reasons": dict(Counter(str(e.get("reason")) for e in yields)),
        },
        "ttfa": ttfa_stats,
        "guard_fallbacks": {
            "silence": {
                "count": len(silence_guards),
                "turns": silence_turns,
            },
            "playing_silence": {"count": len(playing_silence)},
            "span_cap": {"count": len(span_caps)},
        },
        "tts": {
            "requests": len(tts_events),
            "cache_hit": len(tts_hits),
            "cache_hit_ratio": (len(tts_hits) / len(tts_events)) if tts_events else 0.0,
            "request_speeds": dict(Counter(str(e.get("speed")) for e in tts_events)),
            "statuses": dict(Counter(str(e.get("status")) for e in tts_events)),
        },
    }


def align_decisions_to_steps(
    decisions: Sequence[dict[str, Any]],
    dbfs: np.ndarray,
    n_steps: int,
    *,
    offset_rel_s: float = 14.0,
    search_radius: int = 3,
) -> tuple[list[int], dict[str, Any]]:
    """Map each recorded ``decision`` event to its 240 ms WAV step via RMS content matching.

    ``rel_s`` is wall-clock log time and drifts from audio position whenever the client
    sends in bursts, so the primary key is the logged ``rms_dbfs`` (computed on the second
    120 ms half of each full step) matched against :func:`step_dbfs` output. A linear
    ``rel_s`` guess seeds a small local search; ties keep the guess.
    """
    steps: list[int] = []
    errors: list[float] = []
    matched = 0
    for e in decisions:
        rel = float(e["rel_s"])
        pred = int(round((rel - offset_rel_s) / STEP_SECONDS - 1.0))
        pred = min(max(pred, 0), n_steps - 1)
        rms = float(e.get("rms_dbfs", -120.0))
        lo = max(0, pred - search_radius)
        hi = min(n_steps - 1, pred + search_radius)
        best_k, best_d = pred, abs(float(dbfs[pred]) - rms)
        for k in range(lo, hi + 1):
            d = abs(float(dbfs[k]) - rms)
            if d < best_d - 1e-9 or (abs(d - best_d) <= 1e-9 and abs(k - pred) < abs(best_k - pred)):
                best_k, best_d = k, d
        steps.append(best_k)
        errors.append(best_d)
        if best_d <= 1.5:
            matched += 1
    # Decisions are sequential: keep the anchor monotone non-decreasing.
    for i in range(1, len(steps)):
        if steps[i] < steps[i - 1]:
            steps[i] = steps[i - 1]
    meta = {
        "offset_rel_s": offset_rel_s,
        "search_radius_steps": search_radius,
        "decisions": len(steps),
        "rms_match_within_1.5db": matched,
        "rms_match_ratio": (matched / len(steps)) if steps else 0.0,
        "mean_abs_db_err": _median(errors) if errors else 0.0,
    }
    return steps, meta


class StepMapper:
    """Convert ``rel_s`` timestamps to 240 ms step indices via decision anchors."""

    def __init__(self, anchors_rel_s: Sequence[float], anchors_steps: Sequence[int], n_steps: int) -> None:
        pairs = sorted(zip(anchors_rel_s, anchors_steps))
        self.rel = [p[0] for p in pairs]
        self.step = [p[1] for p in pairs]
        self.n_steps = n_steps

    def step_for_rel_s(self, rel_s: float) -> int:
        if not self.rel:
            return 0
        i = bisect_right(self.rel, rel_s)
        if i == 0:
            est = self.step[0] + int(round((rel_s - self.rel[0]) / STEP_SECONDS))
        elif i >= len(self.rel):
            est = self.step[-1] + int(round((rel_s - self.rel[-1]) / STEP_SECONDS))
        else:
            r0, r1 = self.rel[i - 1], self.rel[i]
            s0, s1 = self.step[i - 1], self.step[i]
            frac = 0.0 if r1 <= r0 else (rel_s - r0) / (r1 - r0)
            est = s0 + int(round(frac * (s1 - s0)))
        return min(max(est, 0), self.n_steps - 1)


def _gen_windows(
    events: Sequence[dict[str, Any]],
    mapper: StepMapper,
    decisions: Sequence[dict[str, Any]],
    decision_steps: Sequence[int],
) -> list[tuple[int, int]]:
    """``[reply.start, reply.done|yield)`` rel_s windows mapped to step ranges (gen = no decide()).

    The window opens on the step *after* the ``ACT_SPEAK`` decision that triggered the reply:
    that decide step is what fired the guard/probe, so it must stay in listening mode or the
    recorded ``guard == "silence"`` fallback would be swallowed by the generation window.
    """
    speak_anchors = sorted(
        (float(e["rel_s"]), s)
        for e, s in zip(decisions, decision_steps)
        if e.get("type") == "decision" and e.get("name") == "ACT_SPEAK"
    )
    speak_rels = [a[0] for a in speak_anchors]
    starts = {e.get("utterance_id"): e["rel_s"] for e in events if e.get("type") == "reply.start"}
    ends: dict[Any, float] = {}
    for e in events:
        if e.get("type") in ("reply.done", "yield") and e.get("utterance_id") in starts:
            uid = e["utterance_id"]
            ends[uid] = min(ends.get(uid, e["rel_s"]), e["rel_s"])
    spans = []
    for uid, s_rel in starts.items():
        if uid not in ends:
            continue
        span = _gen_span_for(s_rel, ends[uid], speak_anchors, speak_rels, mapper)
        if span is not None:
            spans.append(span)
    spans.sort()
    merged: list[tuple[int, int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _gen_span_for(
    s_rel: float,
    end_rel: float,
    speak_anchors: Sequence[tuple[float, int]],
    speak_rels: Sequence[float],
    mapper: StepMapper,
) -> tuple[int, int] | None:
    i = bisect_right(speak_rels, s_rel + 0.05) - 1
    if i >= 0:
        a = speak_anchors[i][1] + 1
    else:
        a = mapper.step_for_rel_s(s_rel)
    # Generation length in wall-clock seconds maps to steps at the 240 ms cadence the client
    # streams at; anchor interpolation is unreliable in the decision-sparse gen window.
    gen_steps = int(round((end_rel - s_rel) / STEP_SECONDS))
    b = min(a + max(1, gen_steps), mapper.n_steps)
    return (a, b) if b > a else None


def _uid_gen_ends(
    events: Sequence[dict[str, Any]],
    decisions: Sequence[dict[str, Any]],
    decision_steps: Sequence[int],
    mapper: StepMapper,
) -> dict[Any, int]:
    """``utterance_id -> gen span end step`` recomputed with the same rules as ``_gen_windows``."""
    speak_anchors = sorted(
        (float(e["rel_s"]), s)
        for e, s in zip(decisions, decision_steps)
        if e.get("type") == "decision" and e.get("name") == "ACT_SPEAK"
    )
    speak_rels = [a[0] for a in speak_anchors]
    starts = {e.get("utterance_id"): e["rel_s"] for e in events if e.get("type") == "reply.start"}
    ends: dict[Any, float] = {}
    for e in events:
        if e.get("type") in ("reply.done", "yield") and e.get("utterance_id") in starts:
            uid = e["utterance_id"]
            ends[uid] = min(ends.get(uid, e["rel_s"]), e["rel_s"])
    out: dict[Any, int] = {}
    for uid, s_rel in starts.items():
        if uid not in ends:
            continue
        span = _gen_span_for(s_rel, ends[uid], speak_anchors, speak_rels, mapper)
        if span is not None:
            out[uid] = span[1]
    return out


def _first_non_gen_step(k: int, gen_spans: Sequence[tuple[int, int]], n_steps: int) -> int:
    while k < n_steps and any(a <= k < b for a, b in gen_spans):
        k += 1
    return min(k, n_steps - 1)


def build_step_plan(
    events: Sequence[dict[str, Any]],
    decision_steps: Sequence[int],
    n_steps: int,
    mapper: StepMapper,
) -> tuple[list[str], dict[int, list[str]], set[int], dict[str, Any]]:
    """Per-step replay directives derived from the recorded session lifecycle.

    Returns ``(modes, pre_actions, post_drop_steps, info)`` where ``modes[k]`` is
    ``"gen"`` | ``"playing"`` | ``"listening"`` and ``pre_actions[k]`` lists guard calls
    (``reset`` / ``pause`` / ``pause_keep_heard_false``) applied before step ``k``.
    """
    decisions = [e for e in events if e.get("type") == "decision"]
    gen_spans = _gen_windows(events, mapper, decisions, decision_steps)
    gen_set = {k for a, b in gen_spans for k in range(a, b)}

    # playing flags come from the recorded decision events (session.playing ground truth),
    # carried forward across steps that logged no decision.
    playing_flags: list[tuple[int, bool]] = []
    for e, s in zip(decisions, decision_steps):
        playing_flags.append((s, bool(e.get("playing"))))
    playing_flags.sort()
    modes = ["listening"] * n_steps
    pi = 0
    cur_playing = False
    for k in range(n_steps):
        while pi < len(playing_flags) and playing_flags[pi][0] <= k:
            cur_playing = playing_flags[pi][1]
            pi += 1
        if k in gen_set:
            modes[k] = "gen"
        elif cur_playing:
            modes[k] = "playing"

    pre: dict[int, list[str]] = defaultdict(list)
    post_drop: set[int] = set()

    # guard.reset() on session.start / accepted playback.started.
    for e in events:
        if e.get("type") == "session.start":
            pre[max(0, mapper.step_for_rel_s(float(e["rel_s"])) - 1)].append("reset")
        elif e.get("type") == "playback.started" and e.get("accepted", True):
            pre[mapper.step_for_rel_s(float(e["rel_s"]))].append("reset")

    # reply.start -> guard.reset() as generation begins (server resets right after the
    # triggering decide step, i.e. on the first gen step); reply.done/yield -> guard.pause()
    # once generation ends and stepping resumes.
    starts = {e.get("utterance_id"): e for e in events if e.get("type") == "reply.start"}
    speak_anchors = sorted(
        (float(e["rel_s"]), s)
        for e, s in zip(decisions, decision_steps)
        if e.get("name") == "ACT_SPEAK"
    )
    speak_rels = [a[0] for a in speak_anchors]
    for uid, st in starts.items():
        s_rel = float(st["rel_s"])
        i = bisect_right(speak_rels, s_rel + 0.05) - 1
        reset_step = (speak_anchors[i][1] + 1) if i >= 0 else mapper.step_for_rel_s(s_rel)
        pre[reset_step].append("reset")
    done_ends: dict[Any, float] = {}
    for e in events:
        if e.get("type") in ("reply.done", "yield") and e.get("utterance_id") in starts:
            uid = e["utterance_id"]
            done_ends[uid] = min(done_ends.get(uid, e["rel_s"]), e["rel_s"])
    span_end_by_uid = _uid_gen_ends(events, decisions, decision_steps, mapper)
    for uid in done_ends:
        k = span_end_by_uid.get(uid)
        if k is None:
            k = _first_non_gen_step(mapper.step_for_rel_s(done_ends[uid]), gen_spans, n_steps)
        else:
            k = _first_non_gen_step(k, gen_spans, n_steps)
        pre[k].append("pause")

    # listening.resumed -> pause() / pause(keep_heard=False) / reset() by recorded fields.
    lr_rels = []
    for e in events:
        if e.get("type") == "listening.resumed":
            if e.get("speech_carried"):
                action = "pause"
            elif e.get("carryover_tokens"):
                action = "pause_keep_heard_false"
            else:
                action = "reset"
            k = _first_non_gen_step(mapper.step_for_rel_s(float(e["rel_s"])), gen_spans, n_steps)
            pre[k].append(action)
            lr_rels.append(float(e["rel_s"]))

    # playback.stopped that never produced a logged listening.resumed and was not a
    # yield cut-off starts a fresh span (reset) as a safe default.
    for e in events:
        if e.get("type") != "playback.stopped":
            continue
        rel = float(e["rel_s"])
        if e.get("triggeredByYield"):
            continue  # cut_off_id path: no guard call, no logged listening.resumed
        if any(abs(rel - r) <= 2.0 for r in lr_rels):
            continue
        k = _first_non_gen_step(mapper.step_for_rel_s(rel), gen_spans, n_steps)
        pre[k].append("reset")

    # dropped_idle decisions -> guard.dropped_span() after that step's decide().
    for e, s in zip(decisions, decision_steps):
        if e.get("dropped_idle"):
            post_drop.add(s)

    info = {
        "gen_spans": [{"start_step": a, "end_step": b} for a, b in gen_spans],
        "gen_steps": len(gen_set),
        "playing_flag_steps": sum(1 for m in modes if m == "playing"),
        "pre_action_steps": len(pre),
        "post_drop_steps": len(post_drop),
    }
    return modes, dict(pre), post_drop, info


def _apply_guard_action(guard: ListeningGuard, action: str) -> None:
    if action == "reset":
        guard.reset()
    elif action == "pause":
        guard.pause()
    elif action == "pause_keep_heard_false":
        guard.pause(keep_heard=False)
    else:
        raise ValueError(f"unknown guard action {action!r}")


def replay_guard(
    pcm: np.ndarray,
    events: Sequence[dict[str, Any]],
    decision_steps: Sequence[int],
    mapper: StepMapper,
    *,
    tick_scale: int,
    silence_ticks: int = 6,
) -> dict[str, Any]:
    """Feed the recorded PCM through the real ``ListeningGuard`` under one ``tick_scale``.

    ``decide()`` runs once per 240 ms step exactly like the server's full-step path;
    generation windows get the ``_pop_in_gen_pcm`` treatment (``observe()`` per 120 ms
    substep, no ``decide()``). Span lifecycle comes from :func:`build_step_plan`.
    """
    n_steps = pcm.size // STEP_SAMPLES
    modes, pre, post_drop, plan_info = build_step_plan(events, decision_steps, n_steps, mapper)
    cfg = GuardConfig(
        silence_ticks=silence_ticks,
        playing_silence_guard=True,
        in_gen_silence_skip=True,
        hold_speak_on_voice=False,
    )
    guard = ListeningGuard(cfg, tick_scale=tick_scale)
    half = STEP_SAMPLES // 2

    silence_triggers: list[dict[str, Any]] = []
    span_cap_triggers: list[dict[str, Any]] = []
    heard_events: list[dict[str, Any]] = []
    post_states: dict[int, dict[str, Any]] = {}
    silent_ticks_by_step: list[int] = [-1] * n_steps
    voiced_streak_start: int | None = None
    silent_run = 0  # consecutive silent decide-steps since last voiced step or lifecycle reset
    prev_name: str | None = None
    prev_heard = False
    listening_seconds = 0.0
    last_voiced_step: int | None = None

    for k in range(n_steps):
        chunk = pcm[k * STEP_SAMPLES : (k + 1) * STEP_SAMPLES]
        for action in pre.get(k, ()):
            _apply_guard_action(guard, action)
            if action in ("reset", "pause", "pause_keep_heard_false"):
                # A new span restarts the span clock and the raw silent run; pause()/drop
                # keep voiced_ticks/heard, matching ListeningGuard semantics.
                voiced_streak_start = None if action == "reset" else voiced_streak_start
                silent_run = 0
                listening_seconds = 0.0
        mode = modes[k]
        voiced_observe = False
        step_silent = True
        force: int | None = None
        name: str | None = None
        if mode == "gen":
            s1 = guard.observe(chunk[:half])
            s2 = guard.observe(chunk[half:])
            voiced_observe = not (s1 and s2)
            step_silent = bool(s1 and s2)
        else:
            playing = mode == "playing"
            speech_seen = bool(guard.voiced_in_span or guard.heard)
            force, name = guard.decide(
                chunk,
                playing=playing,
                speech_seen=speech_seen,
                listening_seconds=listening_seconds,
            )
            step_silent = bool(guard.last_silent)
            voiced_observe = not step_silent
            listening_seconds += STEP_SECONDS
            if name == "silence" and not playing and prev_name != "silence":
                silence_triggers.append(
                    {
                        "step": k,
                        "step_ms": k * GUARD_TICK_MS,
                        "silent_ticks": guard.silent_ticks,
                        "silent_run_steps": silent_run + 1,
                        "steps_since_last_voiced": (
                            k - last_voiced_step if last_voiced_step is not None else k + 1
                        ),
                        "heard": bool(guard.heard),
                        "voiced_in_span": bool(guard.voiced_in_span),
                        "forced_decision": CONTROL_NAMES.get(force, str(force)) if force is not None else None,
                        "speech_seen_proxy": speech_seen,
                        "mode": mode,
                    }
                )
            elif name == "span_cap":
                span_cap_triggers.append({"step": k, "step_ms": k * GUARD_TICK_MS, "heard": bool(guard.heard)})
            prev_name = name
        # Voiced-run tracking: a run is consecutive voiced observes, broken by silence
        # or reset() (pause/drop keep the run, matching voiced_ticks persistence).
        if voiced_observe:
            if voiced_streak_start is None:
                voiced_streak_start = k
            last_voiced_step = k
            silent_run = 0
        else:
            voiced_streak_start = None
            silent_run += 1
        if guard.heard and not prev_heard:
            heard_events.append(
                {
                    "heard_step": k,
                    "heard_ms": k * GUARD_TICK_MS,
                    "run_start_step": voiced_streak_start if voiced_streak_start is not None else k,
                    "onset_to_heard_steps": (
                        k - (voiced_streak_start if voiced_streak_start is not None else k) + 1
                    ),
                    "onset_to_heard_ms": (
                        (k - (voiced_streak_start if voiced_streak_start is not None else k) + 1)
                        * GUARD_TICK_MS
                    ),
                    "mode": mode,
                }
            )
        prev_heard = bool(guard.heard)
        if k in post_drop:
            guard.dropped_span(kept_ticks=2)
        if mode != "gen":
            # Recorded guard_state is a post-decide snapshot taken after dropped_span().
            post_states[k] = {
                "heard": bool(guard.heard),
                "quiet_run": int(guard.quiet_run),
                "silent_ticks": int(guard.silent_ticks),
                "voiced_ticks": int(guard.voiced_ticks),
            }
            silent_ticks_by_step[k] = int(guard.silent_ticks)

    # Validation: replayed post-decide state vs the recorded guard_state at each
    # decision anchor (the recorded value is also a post-decide snapshot).
    decisions = [e for e in events if e.get("type") == "decision"]
    field_match = Counter()
    total_compared = 0
    all_match = 0
    for e, s in zip(decisions, decision_steps):
        gs = e.get("guard_state")
        mine = post_states.get(s)
        if not gs or mine is None:
            continue
        total_compared += 1
        ok_all = True
        for f in ("heard", "quiet_run", "silent_ticks", "voiced_ticks"):
            same = mine[f] == gs.get(f)
            field_match[f] += int(same)
            ok_all = ok_all and same
        all_match += int(ok_all)

    heard_delays = [h["onset_to_heard_steps"] for h in heard_events]
    return {
        "tick_scale": tick_scale,
        "silence_ticks_config": silence_ticks,
        "effective_silence_threshold_ticks": guard.ticks(silence_ticks),
        "effective_silence_threshold_ms": guard.ticks(silence_ticks) * GUARD_TICK_MS,
        "heard_threshold_voiced_ticks": guard.ticks(2),
        "heard_threshold_ms": guard.ticks(2) * GUARD_TICK_MS,
        "plan": plan_info,
        "silence_triggers": silence_triggers,
        "silence_trigger_count": len(silence_triggers),
        "span_cap_triggers": span_cap_triggers,
        "heard_events": heard_events,
        "heard_run_count": len(heard_events),
        "heard_onset_delay": {
            "count": len(heard_delays),
            "min_steps": min(heard_delays) if heard_delays else None,
            "median_steps": _median(heard_delays) if heard_delays else None,
            "max_steps": max(heard_delays) if heard_delays else None,
            "min_ms": (min(heard_delays) * GUARD_TICK_MS) if heard_delays else None,
            "median_ms": (_median(heard_delays) * GUARD_TICK_MS) if heard_delays else None,
            "max_ms": (max(heard_delays) * GUARD_TICK_MS) if heard_delays else None,
        },
        "validation_vs_recorded_guard_state": {
            "decisions_compared": total_compared,
            "all_four_fields_match": all_match,
            "all_four_match_ratio": (all_match / total_compared) if total_compared else 0.0,
            "per_field_match": {
                f: {
                    "matched": field_match[f],
                    "compared": total_compared,
                    "ratio": (field_match[f] / total_compared) if total_compared else 0.0,
                }
                for f in ("heard", "quiet_run", "silent_ticks", "voiced_ticks")
            },
        },
        # Post-decide silent_ticks per step (-1 where no decide ran). Used to show how close
        # each replay came to the recorded fallback threshold when step anchoring is ambiguous.
        "silent_ticks_by_step": silent_ticks_by_step,
    }


def _first_tts_per_reply(events: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """First ``tts`` request after each ``reply.start`` is the client's ``is_first_clause`` call."""
    starts = [e["rel_s"] for e in events if e.get("type") == "reply.start"]
    first: dict[int, dict[str, Any]] = {}
    for e in events:
        if e.get("type") != "tts":
            continue
        bucket = bisect_right(starts, float(e["rel_s"]))
        if bucket not in first:
            first[bucket] = e
    return first


def simulate_tts_cache(
    events: Sequence[dict[str, Any]],
    *,
    speed_decimals: int,
    prefetch_speed: float | str,
    first_clause_steps: int,
    default_steps: int,
    prefetch_lead_s: float | None = None,
) -> dict[str, Any]:
    """Replay the logged ``/v1/tts`` requests + clause-0 prefetches through a model of
    ``TtsPipeline``'s cache (exact key, then base-3 steps fallback, 30 s TTL).

    ``prefetch_speed`` is either a float (v0.9.3: fixed server default) or ``"client"``
    (v0.9.4: the speed of that reply's first client request, i.e. the ``client.config``
    synced value). This is a replay *simulation* from logged events, not a live pipeline run.
    """
    tts_events = sorted(
        (e for e in events if e.get("type") == "tts"), key=lambda e: float(e["rel_s"])
    )
    first_per_reply = _first_tts_per_reply(events)
    reply_starts = [float(e["rel_s"]) for e in events if e.get("type") == "reply.start"]
    speeds = [float(e["speed"]) for e in tts_events if isinstance(e.get("speed"), (int, float))]
    lead = prefetch_lead_s if prefetch_lead_s is not None else (_median(
        [float(e.get("elapsed_ms", 150.0)) / 1000.0 for e in tts_events]
    ) or 0.15)

    # (time, kind, payload) — prefetch inserts run before requests at the same rel_s.
    timeline: list[tuple[float, int, dict[str, Any]]] = []
    prefetches = 0
    for e in events:
        if e.get("type") == "clause" and e.get("index") == 0:
            spoken, instr = prepare_speech(
                str(e.get("text") or ""), motions=(), instructions=None, keep_voice_tags=True
            )
            if not spoken:
                continue
            rel = float(e["rel_s"])
            bucket = bisect_right(reply_starts, rel)
            client_speed = None
            if prefetch_speed == "client":
                first = first_per_reply.get(bucket)
                if first is not None and isinstance(first.get("speed"), (int, float)):
                    client_speed = float(first["speed"])
            if client_speed is not None:
                speed = client_speed
            elif prefetch_speed == "client":
                speed = V093_TTS_DEFAULT_SPEED  # no client speed observed: server default
            else:
                speed = float(prefetch_speed)
            timeline.append(
                (
                    rel,
                    0,
                    {
                        "kind": "prefetch",
                        "spoken": spoken,
                        "instructions": instr or "",
                        "speed": speed,
                        "is_first_clause": True,
                        "steps": None,
                        "duration_s": lead,
                    },
                )
            )
            prefetches += 1
    for e in tts_events:
        bucket = bisect_right(reply_starts, float(e["rel_s"]))
        is_first = first_per_reply.get(bucket) is e
        timeline.append(
            (
                float(e["rel_s"]),
                1,
                {
                    "kind": "request",
                    "spoken": str(e.get("spoken_text") or ""),
                    "instructions": str(e.get("instructions") or ""),
                    "speed": float(e.get("speed", 1.0)),
                    "is_first_clause": is_first,
                    "steps": None,  # the /talk client never sends `steps`
                    "duration_s": float(e.get("elapsed_ms", 150.0)) / 1000.0,
                    "event": e,
                },
            )
        )
    timeline.sort(key=lambda item: (item[0], item[1]))

    def key_of(spoken: str, instr: str, speed: float, steps_eff: int) -> tuple:
        return (spoken, instr, round(float(speed), speed_decimals), steps_eff)

    def steps_eff(is_first: bool) -> int:
        return first_clause_steps if is_first else default_steps

    cache: dict[tuple, float] = {}  # key -> completion time (s)
    inflight: dict[tuple, float] = {}  # key -> completion time (s)
    reasons = Counter()
    first_clause_hits = 0
    nonfirst_hits = 0
    requests = 0

    def flush(now: float) -> None:
        for k, done in list(inflight.items()):
            if done <= now:
                inflight.pop(k)
                cache[k] = done
        for k, done in list(cache.items()):
            if now - done > TTS_CACHE_TTL_S:
                cache.pop(k)

    def base3(key: tuple) -> tuple:
        return key[:3]

    for t, _order, item in timeline:
        flush(t)
        if item["kind"] == "prefetch":
            key = key_of(item["spoken"], item["instructions"], item["speed"], steps_eff(True))
            if key in cache or key in inflight:
                continue
            inflight[key] = t + item["duration_s"]
            continue
        requests += 1
        is_first = bool(item["is_first_clause"])
        key = key_of(item["spoken"], item["instructions"], item["speed"], steps_eff(is_first))
        hit_reason = None
        if key in cache:
            hit_reason = "cache_hit"
        elif key in inflight:
            hit_reason = "inflight_hit"
        elif is_first or item["steps"] is None:
            want = base3(key)
            best_key = None
            best_created = -1.0
            for cand, created in inflight.items():
                if cand[:3] == want and created > best_created:
                    best_key, best_created = cand, created
            for cand, created in cache.items():
                if cand[:3] == want and created > best_created:
                    best_key, best_created = cand, created
            if best_key is not None:
                hit_reason = "steps_fallback"
        if hit_reason is not None:
            reasons[hit_reason] += 1
            if is_first:
                first_clause_hits += 1
            else:
                nonfirst_hits += 1
        else:
            reasons["cold_miss"] += 1
            inflight[key] = t + item["duration_s"]

    return {
        "scenario": "replay_simulation_from_logged_events",
        "note": "Theoretical hit counts replayed from events.jsonl through a model of "
        "TtsPipeline's cache (exact key -> base-3 steps fallback, 30 s TTL). Not a live run.",
        "parameters": {
            "speed_decimals": speed_decimals,
            "prefetch_speed": prefetch_speed,
            "first_clause_steps": first_clause_steps,
            "default_steps": default_steps,
            "prefetch_lead_s": lead,
            "cache_ttl_s": TTS_CACHE_TTL_S,
        },
        "prefetches_issued": prefetches,
        "requests": requests,
        "hits": sum(reasons[r] for r in ("cache_hit", "inflight_hit", "steps_fallback")),
        "hit_ratio": (
            sum(reasons[r] for r in ("cache_hit", "inflight_hit", "steps_fallback")) / requests
            if requests
            else 0.0
        ),
        "hits_first_clause": first_clause_hits,
        "hits_nonfirst_clause": nonfirst_hits,
        "reasons": dict(reasons),
        "client_request_speeds": dict(Counter(str(s) for s in speeds)),
    }


def build_report(input_dir: Path, wav_name: str = DEFAULT_WAV_NAME) -> dict[str, Any]:
    events_path = input_dir / "events.jsonl"
    wav_path = input_dir / wav_name
    events = read_events(events_path)
    report: dict[str, Any] = {
        "script": "v094/scripts/replay_talk_log_v094.py",
        "generated_for": "v0.9.4 verification",
        "note": (
            "Offline deterministic replay on the REAL recorded v0.9.3 /talk session "
            "(events.jsonl + mic_conn1.wav). ListeningGuard A/B uses the real "
            "tofu_duplex.server.ListeningGuard/GuardConfig on the recorded 16 kHz PCM; "
            "it is NOT an end-to-end GPU re-run and does not re-run the probe or session FSM."
        ),
        "input": {
            "dir": str(input_dir),
            "events": str(events_path),
            "mic_wav": str(wav_path),
            "wav_exists": wav_path.exists(),
        },
    }
    report["recorded_baseline"] = baseline_stats(events)

    if not wav_path.exists():
        report["guard_replay"] = {"skipped": f"missing {wav_path}"}
        report["tts_cache_simulation"] = _tts_section(events)
        return report

    pcm = read_mic_wav(wav_path)
    n_steps = pcm.size // STEP_SAMPLES
    dbfs = step_dbfs(pcm)
    decisions = [e for e in events if e.get("type") == "decision"]
    decision_steps, align_meta = align_decisions_to_steps(decisions, dbfs, n_steps)
    anchors_rel = [float(e["rel_s"]) for e in decisions]
    mapper = StepMapper(anchors_rel, decision_steps, n_steps)

    replays = {}
    for ts in (2, 1):
        replays[ts] = replay_guard(pcm, events, decision_steps, mapper, tick_scale=ts, silence_ticks=6)

    # Pair each recorded silence-guard fallback with the nearest replay trigger per scale.
    recorded_silence = [
        e for e in decisions if e.get("guard") == "silence" and not e.get("playing")
    ]
    recorded_step = {id(e): s for e, s in zip(decisions, decision_steps)}
    per_turn = []
    for e in recorded_silence:
        s_rec = recorded_step[id(e)]
        row = {
            "recorded_rel_s": e.get("rel_s"),
            "recorded_step": s_rec,
            "recorded_silent_ticks": (e.get("guard_state") or {}).get("silent_ticks"),
            "recorded_forced_decision": CONTROL_NAMES.get(e.get("decision"), str(e.get("decision"))),
        }
        for ts, rep in replays.items():
            cands = rep["silence_triggers"]
            near = min(cands, key=lambda t: abs(t["step"] - s_rec), default=None)
            traj = rep.get("silent_ticks_by_step") or []
            lo, hi = max(0, s_rec - 10), min(len(traj), s_rec + 11)
            peak = max((traj[k] for k in range(lo, hi) if traj[k] >= 0), default=None)
            row[f"tick_scale_{ts}"] = {
                "trigger_step": near["step"] if near is not None and abs(near["step"] - s_rec) <= 25 else None,
                "peak_silent_ticks_within_10_steps": peak,
                "effective_threshold_ticks": rep["effective_silence_threshold_ticks"],
            }
            if near is not None and abs(near["step"] - s_rec) <= 25:
                row[f"tick_scale_{ts}"].update(
                    {
                        "delta_steps_vs_recorded": near["step"] - s_rec,
                        "delta_ms_vs_recorded": (near["step"] - s_rec) * GUARD_TICK_MS,
                        "silent_ticks_at_trigger": near["silent_ticks"],
                        "silent_run_steps": near["silent_run_steps"],
                        "steps_since_last_voiced": near["steps_since_last_voiced"],
                        "heard": near["heard"],
                        "forced_decision": near["forced_decision"],
                    }
                )
        per_turn.append(row)

    for rep in replays.values():
        rep.pop("silent_ticks_by_step", None)
    r2, r1 = replays[2], replays[1]
    comparison = {
        "silence_trigger_count": {"tick_scale_2_v093": r2["silence_trigger_count"], "tick_scale_1_v094": r1["silence_trigger_count"]},
        "heard_run_count": {"tick_scale_2_v093": r2["heard_run_count"], "tick_scale_1_v094": r1["heard_run_count"]},
        "heard_onset_to_heard_ms": {
            "tick_scale_2_v093": r2["heard_onset_delay"],
            "tick_scale_1_v094": r1["heard_onset_delay"],
        },
        "effective_thresholds": {
            "tick_scale_2_v093": {
                "silence_ticks": r2["effective_silence_threshold_ticks"],
                "silence_ms": r2["effective_silence_threshold_ms"],
                "heard_voiced_ticks": r2["heard_threshold_voiced_ticks"],
                "heard_ms": r2["heard_threshold_ms"],
            },
            "tick_scale_1_v094": {
                "silence_ticks": r1["effective_silence_threshold_ticks"],
                "silence_ms": r1["effective_silence_threshold_ms"],
                "heard_voiced_ticks": r1["heard_threshold_voiced_ticks"],
                "heard_ms": r1["heard_threshold_ms"],
            },
        },
    }
    # Median onset->heard delta per paired run is approximated by threshold delta:
    # heard needs ticks(2) voiced ticks -> 4*240=960 ms (ts=2) vs 2*240=480 ms (ts=1).
    comparison["expected_heard_delay_delta_ms"] = (
        r2["heard_threshold_ms"] - r1["heard_threshold_ms"]
    )

    report["guard_replay"] = {
        "method": (
            "Real tofu_duplex.server.ListeningGuard on the recorded mic_conn1.wav PCM, "
            "240 ms full steps (STEP_SAMPLES=3840 @16 kHz), GuardConfig(silence_ticks=6, "
            "playing_silence_guard=True). Generation windows get observe() per 120 ms "
            "substep like _pop_in_gen_pcm; span lifecycle is replayed from events.jsonl."
        ),
        "limitations": (
            "Offline replay, not end-to-end: rel_s log time drifts from WAV position and "
            "decision->step anchors tie in pure-silence regions (-80 dBFS), so gen-window "
            "and trigger steps carry ~+-4 step uncertainty there. Thresholds, heard delays "
            "and trigger ordering are exact; per-turn deltas are approximate."
        ),
        "pcm": {"samples": int(pcm.size), "seconds": round(pcm.size / 16000.0, 3), "steps_240ms": n_steps},
        "alignment": {
            **align_meta,
            "decision_anchor_steps_first_last": [decision_steps[0] if decision_steps else None, decision_steps[-1] if decision_steps else None],
        },
        "tick_scale_2_v093_bug": r2,
        "tick_scale_1_v094_fix": r1,
        "recorded_silence_fallback_turns": per_turn,
        "comparison": comparison,
    }
    report["tts_cache_simulation"] = _tts_section(events)
    return report


def _tts_section(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    recorded = baseline_stats(events)["tts"]
    return {
        "recorded_actual": {
            "requests": recorded["requests"],
            "cache_hit": recorded["cache_hit"],
            "cache_hit_ratio": recorded["cache_hit_ratio"],
        },
        "old_v093": simulate_tts_cache(
            events,
            speed_decimals=V093_SPEED_DECIMALS,
            prefetch_speed=V093_TTS_DEFAULT_SPEED,
            first_clause_steps=V093_FIRST_CLAUSE_STEPS,
            default_steps=V093_DEFAULT_STEPS,
        ),
        "new_v094": simulate_tts_cache(
            events,
            speed_decimals=V094_SPEED_DECIMALS,
            prefetch_speed="client",
            first_clause_steps=V094_FIRST_CLAUSE_STEPS,
            default_steps=V094_DEFAULT_STEPS,
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--wav", default=DEFAULT_WAV_NAME)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    report = build_report(args.input_dir, wav_name=args.wav)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Compact summary on stdout for logs/CI.
    base = report.get("recorded_baseline", {})
    comp = report.get("guard_replay", {}).get("comparison", {})
    tts = report.get("tts_cache_simulation", {})
    summary = {
        "out": str(args.out),
        "turns": base.get("turns", {}).get("reply_start"),
        "ttfa": {k: base.get("ttfa", {}).get(k) for k in ("count", "min_ms", "median_ms", "max_ms", "under_500ms", "under_1000ms")},
        "silence_fallbacks": base.get("guard_fallbacks", {}).get("silence", {}).get("count"),
        "tts_recorded_hit_ratio": base.get("tts", {}).get("cache_hit_ratio"),
        "guard": comp,
        "tts_sim_hits": {
            "old_v093": tts.get("old_v093", {}).get("hits"),
            "new_v094": tts.get("new_v094", {}).get("hits"),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
