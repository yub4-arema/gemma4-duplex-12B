"""Closed-loop backchannel trace collection and CPU calibration grid evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_candidate import _prime_session
from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import ACT_LISTEN, ACT_SPEAK, AUDIO_FRAME_SAMPLES, EVT_LISTENING, STEP_FRAMES
from tofu_duplex.session import SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES


class CaptureBackchannelProbe:
    def __init__(self, probe: OptionCProbe) -> None:
        self.probe = probe
        self.embedding_dim = probe.embedding_dim
        self.bc_records: list[float] = []

    @property
    def has_backchannel(self) -> bool:
        return self.probe.has_backchannel

    def reset_state(self, state_name: str | None = None) -> None:
        self.probe.reset_state(state_name)

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        return self.probe.step(state_name, emb_frames)

    def step_backchannel(self, emb_frames: np.ndarray) -> float:
        p = self.probe.step_backchannel(emb_frames)
        self.bc_records.append(float(p))
        return p


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def prepare_clip_pcm(path: Path, idx: int) -> np.ndarray:
    pcm = dsp.ensure_comfort_floor(dsp.read_wav_16k(path), np.random.default_rng(2000 + idx))
    n_ticks = max(1, (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES)
    if pcm.size < n_ticks * STEP_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])
    return pcm


def clip_meta(rec: dict[str, Any], dataset: str) -> dict[str, Any]:
    meta = rec.get("meta") or {}
    return {
        "id": str(rec.get("id", "")),
        "dataset": dataset,
        "category": str(rec.get("category", "")),
        "subtype": str(rec.get("subtype", "")),
        "speaker": str(rec.get("speaker") or meta.get("speaker") or "unknown"),
        "true_action": int(rec.get("action_id", -1)),
        "total_ms": meta.get("total_ms"),
    }


def collect_one(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    rec: dict[str, Any],
    audio_root: Path,
    dataset: str,
    idx: int,
    v4_asset_root: Path | None = None,
) -> dict[str, Any]:
    wav_path = audio_root / str(rec["audio_path"])
    if not wav_path.is_file() and dataset == "v4_long_val" and v4_asset_root is not None:
        wav_path = v4_asset_root / str(rec["audio_path"])
    pcm = prepare_clip_pcm(wav_path, idx)
    n_ticks = max(1, pcm.size // STEP_SAMPLES)
    cap = CaptureBackchannelProbe(probe)
    cfg = SessionConfig(**probe.session_config_overrides())
    sess = _prime_session(
        engine,
        rec.get("system_text") or "",
        rec.get("history") or [],
        audio_root,
        False,
        cfg,
        3000 + idx,
        probe=cap,
    )
    cap.bc_records = []
    ticks: list[dict[str, Any]] = []
    for t in range(n_ticks):
        pre_n = len(cap.bc_records)
        res = sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
        if res is None:
            continue
        bc_observations = [float(x) for x in cap.bc_records[pre_n:]]
        raw_bc = bc_observations[0] if bc_observations else float("nan")
        ticks.append(
            {
                "t_ms": round((t + 1) * 240.0, 1),
                "decision": int(res.decision),
                "raw_decision": int(res.raw_decision),
                "speech_seen_in_span": bool(sess.speech_seen_in_span),
                "dropped_idle": bool(res.dropped_idle),
                "speak_held": bool(res.speak_held),
                "backchannel_prob": raw_bc,
                "bc_observations": bc_observations,
                "session_backchannel_prob": float(res.backchannel_prob),
                "backchannel": bool(res.backchannel),
            }
        )
        if res.decision == ACT_SPEAK:
            break
    out = clip_meta(rec, dataset)
    out["ticks"] = ticks
    return out


def collect(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    probe = OptionCProbe(args.probe_dir)
    if not probe.has_backchannel:
        raise RuntimeError("collect requires a probe bundle with a backchannel head")
    engine = Gemma4AudioEngine(
        EngineConfig(model_path=args.model, mmproj_path=args.mmproj, require_patched_tokens=False, verify_control_tokens=False)
    )
    duplex_rows = [r for r in read_jsonl(args.duplex_val) if int(r.get("evt_id", -1)) == EVT_LISTENING]
    v4_rows = [r for r in read_jsonl(args.v4_val) if int(r.get("evt_id", -1)) == EVT_LISTENING]
    traces: list[dict[str, Any]] = []
    for dataset, rows in (("duplex_val", duplex_rows), ("v4_long_val", v4_rows)):
        for i, rec in enumerate(rows):
            idx = len(traces)
            traces.append(collect_one(engine, probe, rec, args.audio_root, dataset, idx, args.v4_val.parent))
            if (i + 1) % 25 == 0 or i + 1 == len(rows):
                print(f"{dataset} [{i+1}/{len(rows)}] elapsed={time.perf_counter()-t0:.1f}s", file=sys.stderr, flush=True)
    payload = {
        "version": 1,
        "probe_dir": str(args.probe_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_clips": len(traces),
        "traces": traces,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "clips": len(traces), "elapsed_s": payload["elapsed_s"]}, ensure_ascii=False), flush=True)


def finite(x: float) -> bool:
    return bool(np.isfinite(float(x)))


def simulate_bc(trace: dict[str, Any], cal: dict[str, Any]) -> tuple[list[float], list[float]]:
    ema: float | None = None
    speech_ticks = 0
    cooldown = 0
    streak = 0
    probs: list[float] = []
    fire_ms: list[float] = []
    threshold = float(cal["threshold"])
    alpha = float(cal["ema_alpha"])
    min_speech = max(1, int(cal["min_speech_ticks"]))
    cd_ticks = max(1, int(cal["cooldown_ticks"]))
    need = max(1, int(cal["confirm_ticks"]))
    def update_ema(value: float) -> None:
        nonlocal ema
        if finite(value):
            if ema is None or not finite(ema) or alpha >= 1.0:
                ema = float(value)
            else:
                ema = alpha * float(value) + (1.0 - alpha) * ema

    for tick in trace.get("ticks", []):
        observations = tick.get("bc_observations") or [tick.get("backchannel_prob", float("nan"))]
        update_ema(float(observations[0]))
        prob = float(ema) if ema is not None and finite(ema) else 0.0
        probs.append(prob)
        # IDLE-after-speech and unconfirmed SPEAK become LISTEN only after the backchannel gate branch.
        internal_listen = int(tick.get("raw_decision", -1)) == ACT_LISTEN and int(tick.get("decision", -1)) == ACT_LISTEN and not bool(tick.get("speak_held", False))
        if internal_listen:
            speech_ticks += 1
            if cooldown > 0:
                cooldown -= 1
            candidate = bool(tick.get("speech_seen_in_span")) and speech_ticks >= min_speech and cooldown == 0 and prob >= threshold
            streak = streak + 1 if candidate else 0
            if streak >= need:
                fire_ms.append(float(tick["t_ms"]))
                cooldown = cd_ticks
                streak = 0
        if tick.get("dropped_idle"):
            ema = None
            speech_ticks = 0
            cooldown = 0
            streak = 0
            for value in observations[1:]:
                update_ema(float(value))
    return probs, fire_ms


def overlap_score_times(t_ms: Iterable[float], start_ms: float, end_ms: float) -> list[int]:
    out = []
    for i, t in enumerate(t_ms):
        a = float(t) - 240.0
        b = float(t)
        if a < float(end_ms) and b > float(start_ms):
            out.append(i)
    return out


def match_events(events: list[list[float]], fire_ms: list[float], tolerance_ms: float = 480.0) -> tuple[int, int, int]:
    remaining = list(fire_ms)
    hits = 0
    for s, e in sorted((float(x[0]), float(x[1])) for x in events):
        lo = s - tolerance_ms
        hi = e + tolerance_ms
        found = None
        for j, t in enumerate(remaining):
            if lo <= t <= hi:
                found = j
                break
        if found is not None:
            hits += 1
            remaining.pop(found)
    return hits, len(events) - hits, len(remaining)


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for x in pos:
        for y in neg:
            wins += 1.0 if x > y else 0.5 if x == y else 0.0
    return wins / (len(pos) * len(neg))


def eval_grid_point(traces: list[dict[str, Any]], labels: dict[str, dict[str, Any]], cal: dict[str, Any]) -> dict[str, Any]:
    total_hits = total_fn = total_fp = 0
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    speak_false = speak_n = mid_false = mid_n = idle_noise_false = idle_noise_n = 0
    long_fires = 0
    long_ms = 0.0
    per_clip = []
    for tr in traces:
        ent = labels.get(str(tr["id"]), {})
        probs, fires = simulate_bc(tr, cal)
        raw = [float(x.get("backchannel_prob", float("nan"))) for x in tr.get("ticks", [])]
        times = [float(x["t_ms"]) for x in tr.get("ticks", [])]
        events = ent.get("bc_events_ms") or []
        hits, fn, fp = match_events(events, fires)
        total_hits += hits
        total_fn += fn
        total_fp += fp
        for s, e in events:
            idx = overlap_score_times(times, s, e)
            vals = [raw[i] for i in idx if finite(raw[i])]
            if vals:
                pos_scores.append(max(vals))
        if ent.get("speak_end_pause_ms") is not None:
            s, e = ent["speak_end_pause_ms"]
            idx = overlap_score_times(times, s, e)
            vals = [raw[i] for i in idx if finite(raw[i])]
            if vals:
                neg_scores.append(max(vals))
        subtype = str(tr.get("subtype", ""))
        if subtype.startswith("speak_"):
            speak_n += 1
            speak_false += int(bool(fires))
        if subtype.startswith("listen_mid_"):
            mid_n += 1
            mid_false += int(bool(fires))
        if subtype in ("idle_listening", "noise_listen"):
            idle_noise_n += 1
            idle_noise_false += int(bool(fires))
        if subtype in ("listen_long20s", "listen_pause"):
            long_fires += len(fires)
            long_ms += float(ent.get("total_ms") or tr.get("total_ms") or (times[-1] if times else 0.0))
        per_clip.append({"id": tr["id"], "fires_ms": [round(x, 1) for x in fires], "n_events": len(events)})
    total_events = total_hits + total_fn
    total_fires = total_hits + total_fp
    rec = total_hits / total_events if total_events else 0.0
    prec = total_hits / total_fires if total_fires else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "calibration": dict(cal),
        "event_recall": round(rec, 4),
        "event_precision": round(prec, 4),
        "event_f1": round(f1, 4),
        "event_hits": total_hits,
        "event_misses": total_fn,
        "event_false_alarms": total_fp,
        "pause_auc": auc(pos_scores, neg_scores),
        "speak_false_bc": round(speak_false / max(1, speak_n), 4),
        "mid_false_bc": round(mid_false / max(1, mid_n), 4),
        "idle_noise_false_bc": round(idle_noise_false / max(1, idle_noise_n), 4),
        "bc_per_min_long": round(long_fires / max(1e-9, long_ms / 60000.0), 3),
        "counts": {"speak": speak_n, "mid": mid_n, "idle_noise": idle_noise_n, "events": total_events, "fires": total_fires},
        "per_clip": per_clip,
    }


def parse_float_list(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def grid(args: argparse.Namespace) -> None:
    payload = json.loads(args.traces_json.read_text(encoding="utf-8"))
    traces = payload.get("traces", [])
    label_payload = json.loads(args.labels_json.read_text(encoding="utf-8"))
    labels = {str(c["id"]): c for c in label_payload.get("clips", [])}
    rows = []
    for threshold in parse_float_list(args.thresholds):
        for ema_alpha in parse_float_list(args.ema_alphas):
            for min_speech in parse_int_list(args.min_speech_ticks):
                for cooldown in parse_int_list(args.cooldown_ticks):
                    for confirm in parse_int_list(args.confirm_ticks):
                        cal = {
                            "threshold": threshold,
                            "ema_alpha": ema_alpha,
                            "min_speech_ticks": min_speech,
                            "cooldown_ticks": cooldown,
                            "confirm_ticks": confirm,
                        }
                        rows.append(eval_grid_point(traces, labels, cal))
    rows.sort(key=lambda r: (r["event_f1"], r["event_recall"], -r["speak_false_bc"], -r["mid_false_bc"]), reverse=True)
    out = {"version": 1, "n_points": len(rows), "results": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "n_points": len(rows), "best": rows[0] if rows else None}, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "grid"], required=True)
    ap.add_argument("--probe-dir", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--mmproj")
    ap.add_argument("--audio-root", type=Path, default=Path("v09"))
    ap.add_argument("--duplex-val", type=Path, default=Path("v09/data/duplex_v2/val.jsonl"))
    ap.add_argument("--v4-val", type=Path, default=Path("v091/work/v4_long_assets/v4_long_val.jsonl"))
    ap.add_argument("--traces-json", type=Path)
    ap.add_argument("--labels-json", type=Path, default=Path("v091/work/bc_labels_train_val.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thresholds", default="0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--ema-alphas", default="0.7,0.85,1.0")
    ap.add_argument("--min-speech-ticks", default="3,5,8")
    ap.add_argument("--cooldown-ticks", default="8,12,16")
    ap.add_argument("--confirm-ticks", default="1,2")
    args = ap.parse_args()
    if args.mode == "collect":
        if args.probe_dir is None or not args.model or not args.mmproj:
            raise SystemExit("collect requires --probe-dir --model --mmproj")
        collect(args)
    else:
        if args.traces_json is None:
            raise SystemExit("grid requires --traces-json")
        grid(args)


if __name__ == "__main__":
    main()
