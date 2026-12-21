"""Closed-loop validation suite for LISTENING probe candidates."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_candidate import _confirmed_action, _playback_speech_confirmed, _prime_session, aggregate_records
from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, EVT_LISTENING, EVT_PLAYING, STEP_FRAMES, AUDIO_FRAME_SAMPLES
from tofu_duplex.session import DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def padded_clip(path: Path, seed: int, pad: bool = True) -> np.ndarray:
    pcm = dsp.ensure_comfort_floor(dsp.read_wav_16k(path), np.random.default_rng(seed))
    if not pad:
        return pcm
    n_ticks = max(1, (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES)
    if pcm.size < n_ticks * STEP_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])
    return pcm


def run_val_rows(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    cfg: SessionConfig,
    rows: list[dict[str, Any]],
    audio_root: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, rec in enumerate(rows):
        evt_id = int(rec["evt_id"])
        true_act = int(rec["action_id"])
        category = str(rec.get("category", ""))
        meta = rec.get("meta") or {}
        pcm = padded_clip(audio_root / str(rec["audio_path"]), 2000 + idx)
        n_ticks = pcm.size // STEP_SAMPLES
        lead_in = float(meta.get("lead_in_ms") or 0.0)
        onset_tick = int(lead_in // 240.0)
        sess = _prime_session(
            engine,
            rec.get("system_text") or "",
            rec.get("history") or [],
            audio_root,
            evt_id == EVT_PLAYING,
            cfg,
            3000 + idx,
            probe=probe,
        )
        ticks: list[int] = []
        drops = 0
        onset_drops = 0
        for t in range(n_ticks):
            res = sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
            if res is None:
                continue
            ticks.append(res.decision)
            if res.dropped_idle:
                drops += 1
                onset_drops += int(t >= onset_tick)
            if evt_id == EVT_LISTENING and res.decision == ACT_SPEAK:
                break
            if evt_id == EVT_PLAYING and res.decision == ACT_YIELD:
                break
        latched = _playback_speech_confirmed(ticks, cfg.speech_onset_confirm_ticks) if evt_id == EVT_PLAYING else sess.speech_seen_in_span
        pred_act = _confirmed_action(evt_id, ticks, latched)
        speak_lat = None
        if true_act == ACT_SPEAK and evt_id == EVT_LISTENING and pred_act == ACT_SPEAK:
            fire_ms = (ticks.index(ACT_SPEAK) + 1) * 240.0
            sdur = float(meta.get("speech_dur_ms") or 0.0)
            if sdur > 0.0:
                speech_end_ms = lead_in + sdur
            else:
                total_ms = float(meta.get("total_ms") or (pcm.size / 16.0))
                speech_end_ms = max(0.0, total_ms - float(meta.get("measured_pause_ms") or 0.0))
            speak_lat = max(0.0, fire_ms - speech_end_ms)
        yield_lat = None
        if true_act == ACT_YIELD and evt_id == EVT_PLAYING and pred_act == ACT_YIELD:
            yield_lat = max(0.0, (ticks.index(ACT_YIELD) + 1) * 240.0 - lead_in)
        if (idx + 1) % 100 == 0 or idx + 1 == len(rows):
            print(f"[val {idx + 1}/{len(rows)}]", file=sys.stderr, flush=True)
        records.append(
            {
                "id": rec.get("id"),
                "category": category,
                "subtype": str(rec.get("subtype", "")),
                "speaker": str(rec.get("speaker") or meta.get("speaker") or "unknown"),
                "evt_id": evt_id,
                "true_action": true_act,
                "pred_action": pred_act,
                "n_ticks": len(ticks),
                "drops": drops,
                "onset_drops": onset_drops,
                "speak_latency_ms": speak_lat,
                "yield_latency_ms": yield_lat,
            }
        )
    return records


def eval_ambient_prompts(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    cfg: SessionConfig,
    rows: list[dict[str, Any]],
    audio_root: Path,
    prompts: list[str],
) -> dict[str, Any]:
    idle_rows = [r for r in rows if str(r.get("category", "")) == "idle" and int(r["evt_id"]) == EVT_LISTENING]
    pieces = [padded_clip(audio_root / str(r["audio_path"]), 7000 + i, pad=False) for i, r in enumerate(idle_rows)]
    pcm = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    n_ticks = (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES
    if pcm.size < n_ticks * STEP_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])
    seconds = n_ticks * 0.24
    per_prompt = []
    total_ff = 0
    total_seconds = 0.0
    for pi, system_text in enumerate(prompts):
        sess = DuplexSession(engine, system_text=system_text, history=[], cfg=cfg, seed=9900 + pi, probe=probe)
        sess.start(playing=False)
        ff = 0
        for t in range(n_ticks):
            res = sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
            if res is not None and res.decision == ACT_SPEAK:
                ff += 1
                sess.start(playing=False)
        rate = ff / (seconds / 60.0) if seconds > 0 else 0.0
        per_prompt.append({"prompt_id": pi, "false_fires": ff, "rate_per_min": round(rate, 4)})
        print(f"[ambient {pi + 1}/{len(prompts)} false_fires={ff}]", file=sys.stderr, flush=True)
        total_ff += ff
        total_seconds += seconds
    return {
        "n_idle_clips": len(idle_rows),
        "seconds_per_prompt": round(seconds, 2),
        "per_prompt": per_prompt,
        "false_fires": total_ff,
        "seconds": round(total_seconds, 2),
        "rate_per_min": round(total_ff / (total_seconds / 60.0), 4) if total_seconds > 0 else 0.0,
    }


def eval_v4_long(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    cfg: SessionConfig,
    rows: list[dict[str, Any]],
    audio_root: Path,
) -> dict[str, Any]:
    rows = [r for r in rows if str(r.get("subtype", "")) == "listen_pause"]
    hits = 0
    latencies: list[float] = []
    onset_drops: list[int] = []
    details = []
    for idx, rec in enumerate(rows):
        meta = rec.get("meta") or {}
        spans = meta.get("spans") or [[0.0, 0.0]]
        lead_in = float(spans[0][0])
        speech_end = float(spans[-1][1])
        onset_tick = int(lead_in // 240.0)
        pcm = padded_clip(audio_root / str(rec["audio_path"]), 12000 + idx)
        sess = _prime_session(
            engine,
            rec.get("system_text") or "",
            rec.get("history") or [],
            audio_root,
            False,
            cfg,
            13000 + idx,
            probe=probe,
        )
        fire_tick = None
        drops = 0
        for t in range(pcm.size // STEP_SAMPLES):
            res = sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
            if res is None:
                continue
            if res.dropped_idle and t >= onset_tick:
                drops += 1
            if res.decision == ACT_SPEAK:
                fire_tick = t
                break
        hit = fire_tick is not None
        hits += int(hit)
        latency = None
        signed_latency = None
        if hit:
            signed_latency = round((fire_tick + 1) * 240.0 - speech_end, 1)
            latency = max(0.0, signed_latency)
            latencies.append(latency)
        onset_drops.append(drops)
        details.append({"id": rec.get("id"), "hit": hit, "latency_ms": latency, "signed_latency_ms": signed_latency, "onset_drops": drops})
        if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
            print(f"[v4_long {idx + 1}/{len(rows)} hits={hits}]", file=sys.stderr, flush=True)
    signed = [r["signed_latency_ms"] for r in details if r["signed_latency_ms"] is not None]
    return {
        "n": len(rows),
        "long_speak_recall": round(hits / max(1, len(rows)), 4),
        "long_speak_latency_median_ms": round(float(np.median(latencies)), 1) if latencies else None,
        "long_onset_drops_mean": round(float(np.mean(onset_drops)), 4) if onset_drops else 0.0,
        "long_early_fire_count": sum(x < 0.0 for x in signed),
        "long_post_end_recall": round(sum(x >= 0.0 for x in signed) / max(1, len(rows)), 4),
        "records": details,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--idle-bias", type=float, default=None)
    ap.add_argument("--speak-bias", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--val-dataset", type=Path, default=REPO / "v09" / "data" / "duplex_v2" / "val.jsonl")
    ap.add_argument("--audio-root", type=Path, default=REPO / "v09")
    ap.add_argument("--prompts-json", type=Path, default=None)
    ap.add_argument("--v4-val-jsonl", type=Path, default=None)
    ap.add_argument("--v4-audio-root", type=Path, default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--n-batch", type=int, default=2048)
    ap.add_argument("--n-ubatch", type=int, default=512)
    ap.add_argument("--n-threads", type=int, default=8)
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    probe = OptionCProbe(args.probe_dir)
    overrides = probe.session_config_overrides()
    if args.idle_bias is not None:
        overrides.setdefault("listening_bias", {})[ACT_IDLE] = float(args.idle_bias)
    if args.speak_bias is not None:
        overrides.setdefault("listening_bias", {})[ACT_SPEAK] = float(args.speak_bias)
    if args.alpha is not None:
        overrides["logit_ema_alpha_listening"] = float(args.alpha)
    cfg = SessionConfig(**overrides)
    engine = Gemma4AudioEngine(
        EngineConfig(
            model_path=args.model,
            mmproj_path=args.mmproj,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_batch=args.n_batch,
            n_ubatch=args.n_ubatch,
            n_threads=args.n_threads,
            require_patched_tokens=False,
            verify_control_tokens=False,
        )
    )

    rows = load_rows(args.val_dataset)
    records = run_val_rows(engine, probe, cfg, rows, args.audio_root)
    result: dict[str, Any] = {
        "probe_dir": str(args.probe_dir),
        "calibration_override": {"idle_bias": args.idle_bias, "speak_bias": args.speak_bias, "alpha": args.alpha},
        "val": aggregate_records(records),
        "val_records": records,
    }

    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))["val"]
        result["val_ambient_11prompts"] = eval_ambient_prompts(engine, probe, cfg, rows, args.audio_root, prompts)

    if args.v4_val_jsonl is not None:
        v4_rows = load_rows(args.v4_val_jsonl)
        result["v4_val_long"] = eval_v4_long(engine, probe, cfg, v4_rows, args.v4_audio_root or args.audio_root)

    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    printable = dict(result)
    printable.pop("val_records", None)
    if "v4_val_long" in printable:
        printable["v4_val_long"] = {k: v for k, v in printable["v4_val_long"].items() if k != "records"}
    print(json.dumps(printable, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
