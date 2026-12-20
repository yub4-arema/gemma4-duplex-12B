"""Runtime-aligned feature extraction for v0.9.1 LISTENING head.

Unlike legacy extraction (force ACT_LISTEN from tick 0, accumulating seconds of silence in KV/GRU),
this extractor matches `DuplexSession(..., auto=True)` at runtime:
  - For t < onset_tick (pre-speech silence): feeds `force_decision=ACT_IDLE`, triggering the real
    `_drop_idle_span()` (KV rewind to last 480 ms + GRU reset + 480 ms re-observe).
  - For t >= onset_tick (speech onward): feeds `force_decision=ACT_LISTEN`, recording the exact
    hidden-state sequence `[re-observed 480 ms (<=2 ticks)] + [onset .. end]` that the GRU sees
    at runtime after IDLE rewind.
  - For `idle` clips (no speech): extracts short 2-3 tick post-rewind windows matching real ambient idle.
  - Also supports `--mode legacy` for clean A/B comparison on identical clips/splits.

Output NPZ:
  For each clip id `cid`:
    `{cid}__X`: float16 [T, 7680]  (pool6_mean_last)
    `{cid}__y`: int8    [T]        (0=IDLE, 1=LISTEN, 2=SPEAK, -100=ignore)
    `{cid}__meta`: JSON string with category, subtype, speaker, onset_idx, speech_end_idx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # v091/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    EVT_LISTENING,
    STEP_FRAMES,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 = 240 ms
IGNORE = -100


class SpanRecorder:
    """Drop-in probe that records the active post-reset hidden-state sequence."""

    embedding_dim = 3840

    def __init__(self) -> None:
        self.cur_span: list[np.ndarray] = []
        self.idle_windows: list[list[np.ndarray]] = []
        self.reset_count = 0

    def reset_state(self, state_name: str | None = None) -> None:
        self.reset_count += 1
        self.cur_span = []

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        if state_name == "listening":
            e = np.asarray(emb_frames, dtype=np.float32)
            self.cur_span.append(np.concatenate([e.mean(0), e[-1]]).astype(np.float16))
        return {ACT_IDLE: 0.0, ACT_LISTEN: 0.0, ACT_SPEAK: 0.0, ACT_YIELD: 0.0}


def prime_listening(
    engine: Gemma4AudioEngine,
    system_text: str,
    history_raw: list[dict[str, Any]],
    audio_root: Path,
    rec: SpanRecorder,
    seed: int,
) -> DuplexSession:
    turns = [
        HistoryTurn(
            user_text=h.get("user_text"),
            user_audio_n_tokens=h.get("user_audio_n_tokens"),
            user_audio_path=h.get("user_audio_path"),
            ai_text=h.get("ai_text") or "",
            evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
        )
        for h in history_raw
    ]
    live_from = next((i for i, t in enumerate(turns) if t.user_text is None), len(turns))
    sess = DuplexSession(engine, system_text=system_text, history=turns[:live_from], cfg=SessionConfig(), seed=seed, probe=rec)
    if live_from >= len(turns):
        sess.start(playing=False)
        return sess
    sess.start(playing=False)
    for i in range(live_from, len(turns)):
        t = turns[i]
        if t.user_text is None and t.user_audio_path:
            pcm = dsp.read_wav_16k(audio_root / t.user_audio_path)
            rem = (-pcm.size) % AUDIO_FRAME_SAMPLES
            if rem:
                pcm = np.concatenate([pcm, np.zeros(rem, dtype=np.float32)])
            res = sess.step_audio(pcm, force_decision=ACT_SPEAK)
            sess.enter_playing(None, res.audio_tokens_in_turn if res else None, t.ai_text)
        else:
            sil = dsp.ensure_comfort_floor(np.zeros(STEP_SAMPLES, dtype=np.float32), np.random.default_rng(1))
            sess.step_audio(sil, force_decision=ACT_SPEAK)
            sess.enter_playing(t.user_text, None, t.ai_text)
        sess.transition_playing_to_listening(spoken_prefix=t.ai_text, triggered_by_yield=False)
    return sess


def _clip_timing_ms(rec: dict[str, Any], n_samples: int) -> tuple[float, float, bool]:
    meta = rec.get("meta") or {}
    spans = meta.get("spans")
    forced_idle = False
    if "lead_in_ms" not in meta and spans is not None:
        if not spans:
            lead_in = 0.0
            end_ms = -1.0
            forced_idle = True
        else:
            lead_in = float(spans[0][0])
            end_ms = float(spans[-1][1])
    else:
        lead_in = float(meta.get("lead_in_ms") or 0.0)
        sdur = float(meta.get("speech_dur_ms") or 0.0)
        if sdur > 0.0:
            end_ms = lead_in + sdur
        else:
            total_ms = float(meta.get("total_ms") or (n_samples / 16.0))
            end_ms = max(0.0, total_ms - float(meta.get("measured_pause_ms") or 0.0))
    return lead_in, end_ms, forced_idle


def extract_one(
    engine: Gemma4AudioEngine,
    rec_row: dict[str, Any],
    audio_root: Path,
    mode: str,
    seed: int,
    system_text: str | None = None,
    prompt_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    pcm = dsp.ensure_comfort_floor(dsp.read_wav_16k(audio_root / str(rec_row["audio_path"])), np.random.default_rng(seed))
    n_ticks = max(1, (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES)
    if pcm.size < n_ticks * STEP_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])
    if n_ticks < 1:
        return None

    meta = rec_row.get("meta") or {}
    category = str(rec_row.get("category", ""))
    true_act = int(rec_row["action_id"])
    lead_in, speech_end_ms, forced_idle = _clip_timing_ms(rec_row, pcm.size)
    onset_tick = min(n_ticks, max(0, int(lead_in // 240.0)))
    is_idle_clip = category == "idle" or true_act == ACT_IDLE or forced_idle
    end_ms_for_labels = -1.0 if is_idle_clip else speech_end_ms

    recorder = SpanRecorder()
    closed_spans: list[list[np.ndarray]] = []
    orig_reset = recorder.reset_state

    def capturing_reset(state_name: str | None = None) -> None:
        if recorder.cur_span:
            closed_spans.append(list(recorder.cur_span))
        orig_reset(state_name)

    recorder.reset_state = capturing_reset  # type: ignore[method-assign]

    sess = prime_listening(
        engine,
        system_text if system_text is not None else (rec_row.get("system_text") or ""),
        rec_row.get("history") or [],
        audio_root,
        recorder,
        seed=seed,
    )

    if mode == "legacy" or (is_idle_clip and (seed % 5 == 0)):
        # Legacy continuous stream (also kept for 20% of idle clips to prevent long-silence drift)
        for t in range(n_ticks):
            sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_LISTEN, auto=False)
        X = np.stack(recorder.cur_span, axis=0)
        T = X.shape[0]
        if is_idle_clip:
            y = np.zeros(T, dtype=np.int8)
            end_idx = -1
        elif true_act == ACT_SPEAK:
            end_ms = end_ms_for_labels
            end_t = min(T - 1, max(onset_tick + 1, int(end_ms // 240.0)))
            y = np.full(T, 1, dtype=np.int8)
            y[:onset_tick] = 0
            if end_ms - end_t * 240.0 > 120.0 and end_t + 1 < T:
                y[end_t] = IGNORE
                y[end_t + 1 :] = 2
            else:
                y[end_t:] = 2
            end_idx = end_t
        else:
            y = np.full(T, 1, dtype=np.int8)
            y[:onset_tick] = 0
            end_idx = -1
        info = {"category": category, "subtype": rec_row.get("subtype"), "speaker": rec_row.get("speaker"), "prefix_len": 0, "onset_idx": onset_tick, "end_idx": end_idx, "mode": mode}
        info.update({"prompt_id": prompt_id, "lead_in_ms": round(lead_in, 1), "speech_end_ms": round(end_ms_for_labels, 1), "onset_tick": onset_tick, "orig_id": str(rec_row.get("id", ""))})
        return X, y, info

    if is_idle_clip:
        # Run real _drop_idle_span every tick and keep the last post-rewind window seen right before decision
        for t in range(n_ticks):
            sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_IDLE, auto=False)
        # Pick the richest closed window (usually 3 ticks: 480ms re-observed + 1 new tick)
        win = closed_spans[-1] if closed_spans else recorder.cur_span
        X = np.stack(win, axis=0)
        y = np.zeros(X.shape[0], dtype=np.int8)
        info = {"category": category, "subtype": rec_row.get("subtype"), "speaker": rec_row.get("speaker"), "prefix_len": 0, "onset_idx": -1, "end_idx": -1, "mode": mode}
        info.update({"prompt_id": prompt_id, "lead_in_ms": round(lead_in, 1), "speech_end_ms": round(end_ms_for_labels, 1), "onset_tick": onset_tick, "orig_id": str(rec_row.get("id", ""))})
        return X, y, info

    # Speech clips (speak / listen / tofulive) under runtime_aligned mode
    for t in range(onset_tick):
        sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_IDLE, auto=False)
    prefix_len = len(recorder.cur_span)  # <= 2 ticks (480 ms lookback re-observed by _drop_idle_span)
    for t in range(onset_tick, n_ticks):
        sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_LISTEN, auto=False)

    X = np.stack(recorder.cur_span, axis=0)
    T = X.shape[0]
    y = np.full(T, 1, dtype=np.int8)
    y[:prefix_len] = 0
    end_idx = -1
    if true_act == ACT_SPEAK:
        end_ms = end_ms_for_labels
        rel_end = max(1, int(end_ms // 240.0) - onset_tick)
        end_idx = min(T - 1, prefix_len + rel_end)
        if (end_ms - int(end_ms // 240.0) * 240.0) > 120.0 and end_idx + 1 < T:
            y[end_idx] = IGNORE
            y[end_idx + 1 :] = 2
        else:
            y[end_idx:] = 2

    info = {"category": category, "subtype": rec_row.get("subtype"), "speaker": rec_row.get("speaker"), "prefix_len": prefix_len, "onset_idx": prefix_len, "end_idx": end_idx, "mode": mode}
    info.update({"prompt_id": prompt_id, "lead_in_ms": round(lead_in, 1), "speech_end_ms": round(end_ms_for_labels, 1), "onset_tick": onset_tick, "orig_id": str(rec_row.get("id", ""))})
    return X, y, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output .npz path (or prefix when --n-workers > 1)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--mode", choices=["runtime_aligned", "legacy"], default="runtime_aligned")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-category", default="")
    ap.add_argument("--only-subtypes", default="")
    ap.add_argument("--prompts-json", type=Path, default=None)
    ap.add_argument("--prompt-split", choices=["train", "val"], default="train")
    ap.add_argument("--id-prefix", default="")
    ap.add_argument("--key-suffix", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if int(r["evt_id"]) == EVT_LISTENING]
    if args.only_category:
        rows = [r for r in rows if str(r.get("category", "")) == args.only_category]
    if args.only_subtypes:
        keep = {x.strip() for x in args.only_subtypes.split(",") if x.strip()}
        rows = [r for r in rows if str(r.get("subtype", "")) in keep]
    if args.limit > 0:
        rows = rows[: args.limit]
    rows = rows[args.worker :: args.n_workers]

    engine = Gemma4AudioEngine(
        EngineConfig(model_path=args.model, mmproj_path=args.mmproj, require_patched_tokens=False, verify_control_tokens=False)
    )
    prompts = None
    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))[args.prompt_split]
        if not prompts:
            raise ValueError(f"No prompts for split {args.prompt_split!r}")
    arrays: dict[str, Any] = {}
    metas: dict[str, Any] = {}
    key_suffix = args.key_suffix or ("__full" if args.only_category else "")
    for idx, r in enumerate(rows):
        cid = str(r["id"])
        pid = zlib.crc32(cid.encode("utf-8")) % len(prompts) if prompts is not None else None
        selected_system_text = prompts[pid] if prompts is not None else None
        res = extract_one(engine, r, args.audio_root, args.mode, seed=10000 + args.worker * 100000 + idx, system_text=selected_system_text, prompt_id=pid)
        if res is None:
            continue
        X, y, info = res
        key_id = f"{args.id_prefix}{cid}{key_suffix}"
        arrays[f"{key_id}__X"] = X
        arrays[f"{key_id}__y"] = y
        metas[key_id] = info
        if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
            print(f"[w{args.worker} {idx+1}/{len(rows)}] mode={args.mode} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out_npz = args.out if args.n_workers == 1 else args.out.with_name(f"{args.out.stem}_w{args.worker}.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **arrays)
    out_npz.with_suffix(".meta.json").write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(metas)} clips to {out_npz} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
