"""Evaluate real-microphone barge-in yield latency on the calculus-of-variations log (yield_ref.jsonl)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_metrics as em
from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import ACT_YIELD, AUDIO_FRAME_SAMPLES, STEP_FRAMES
from tofu_duplex.server import DEFAULT_TALK_PROMPT
from tofu_duplex.session import DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 = 240 ms


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default=os.environ.get("RAIL_ARTIFACT") or str(REPO / "v09" / "work" / "probe_bundles" / "option_c_v4"))
    ap.add_argument("--ref", default=str(ROOT / "data" / "salvaged" / "yield_ref.jsonl"))
    ap.add_argument("--mic-wav", default=str(REPO / "v09" / "work" / "talk_logs" / "20261216_000545" / "mic_conn1.wav"))
    ap.add_argument("--model", default=str(Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"))
    ap.add_argument("--mmproj", default=str(Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"))
    ap.add_argument("--pre-s", type=float, default=1.2, help="Seconds before onset_wav_s to start PLAYING window")
    ap.add_argument("--post-s", type=float, default=4.0, help="Seconds after onset_wav_s to wait for YIELD")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rail-output", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    probe = OptionCProbe(args.probe_dir)
    cfg = SessionConfig(**probe.session_config_overrides())
    engine = Gemma4AudioEngine(
        EngineConfig(model_path=args.model, mmproj_path=args.mmproj, require_patched_tokens=False, verify_control_tokens=False)
    )
    mic = dsp.read_wav_16k(Path(args.mic_wav))
    refs = [json.loads(l) for l in Path(args.ref).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Only playing_barge_in rows (u2..u6, u9 = 6 items)
    refs = [r for r in refs if r.get("reason") == "playing_barge_in"]

    results: list[dict[str, Any]] = []
    for idx, r in enumerate(refs):
        onset_s = float(r["onset_wav_s"])
        start_s = max(0.0, onset_s - args.pre_s)
        end_s = min(mic.size / 16000.0, onset_s + args.post_s)
        seg = mic[int(round(start_s * 16000)) : int(round(end_s * 16000))]
        n_ticks = seg.size // STEP_SAMPLES

        sess = DuplexSession(engine, system_text=DEFAULT_TALK_PROMPT, history=[], cfg=cfg, seed=4000 + idx, probe=probe)
        sess.start(playing=True)
        fire_s: float | None = None
        early_fire = False
        for t in range(n_ticks):
            chunk = seg[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES]
            res = sess.step_audio(chunk, auto=True)
            if res is not None and res.decision == ACT_YIELD:
                wav_t = start_s + (t + 1) * 0.24
                if wav_t < onset_s - 0.12:
                    early_fire = True
                    continue
                fire_s = wav_t
                break
        lat_ms = (fire_s - onset_s) * 1000.0 if fire_s is not None else None
        results.append(
            {
                "id": r["id"],
                "onset_wav_s": onset_s,
                "fire_wav_s": round(fire_s, 3) if fire_s is not None else None,
                "latency_ms": round(lat_ms, 1) if lat_ms is not None else None,
                "detected": fire_s is not None,
                "early_fire": early_fire,
            }
        )

    lats = [r["latency_ms"] for r in results if r["latency_ms"] is not None]
    hits = [r["detected"] for r in results]
    med_ci = em.bootstrap_stat(lats, "median").to_dict() if lats else {"value": float("inf"), "ci_low": float("inf"), "ci_high": float("inf"), "n": 0}
    rec_ci = em.bootstrap_proportion(hits).to_dict()
    payload = {
        "probe_dir": str(args.probe_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "recall": rec_ci,
        "latency_ms": med_ci,
        "items": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.rail_output:
        print(em.format_rail_output(med_ci["value"], {"yield_real_rec": rec_ci["value"], "yield_real_ms": med_ci["value"]}))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if (rec_ci["value"] >= 0.85 and med_ci["value"] <= 600.0) else 1)


if __name__ == "__main__":
    main()
