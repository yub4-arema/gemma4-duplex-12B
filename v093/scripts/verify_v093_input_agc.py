"""Quantify server-side StreamingAGC behaviour on the recorded Discord microphone input."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex.audio_dsp import StreamingAGC  # noqa: E402

DEFAULT_WAV = ROOT.parent / "v092" / "work" / "discord_logs" / "20261221_151759" / "mic_conn1.wav"
OUT_DIR = ROOT / "work" / "verify_v093"
FRAME = 640  # 40 ms, matching the browser and Discord bridge websocket audio frames


def _dbfs_frames(frames: np.ndarray) -> np.ndarray:
    x = frames.astype(np.float64)
    rms = np.sqrt(np.mean(x * x, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-12))


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        if sw != 2:
            raise ValueError(f"expected PCM16 wav, got sample width {sw}")
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1).astype(np.float32)
    return arr, sr


def _stats(vals: np.ndarray) -> dict[str, float]:
    return {
        "min": round(float(np.min(vals)), 1),
        "p10": round(float(np.percentile(vals, 10)), 1),
        "median": round(float(np.median(vals)), 1),
        "p90": round(float(np.percentile(vals, 90)), 1),
        "max": round(float(np.max(vals)), 1),
    }


def analyze(path: Path, start_s: float = 540.0, end_s: float = 560.0) -> dict:
    arr, sr = _read_wav(path)
    usable = arr.size // FRAME * FRAME
    x = arr[:usable].reshape(-1, FRAME)
    agc = StreamingAGC(enabled=True)
    y = np.empty_like(x)
    gains = np.empty(x.shape[0], dtype=np.float32)
    for i in range(x.shape[0]):
        y[i] = agc.process(x[i])
        gains[i] = agc.current_gain_db

    in_db = _dbfs_frames(x)
    out_db = _dbfs_frames(y)
    i0 = int(start_s * sr / FRAME)
    i1 = min(x.shape[0], int(end_s * sr / FRAME))
    region_in = in_db[i0:i1]
    region_out = out_db[i0:i1]

    quiet_mask = (region_in >= -55.0) & (region_in <= -45.0)
    silence_mask = region_in <= -90.0
    global_noise_mask = in_db <= -66.0
    quiet_vals = region_out[quiet_mask]
    silence_vals = region_out[silence_mask]
    noise_equal = bool(np.all(y[global_noise_mask] == x[global_noise_mask]))

    report = {
        "wav": str(path),
        "sample_rate": sr,
        "duration_s": round(arr.size / sr, 2),
        "frame_ms": 40,
        "region": {"start_s": start_s, "end_s": end_s, "frames": int(i1 - i0)},
        "input_dbfs": _stats(region_in),
        "output_dbfs": _stats(region_out),
        "quiet_input_minus55_to_minus45": {
            "frames": int(np.sum(quiet_mask)),
            "input_median_dbfs": round(float(np.median(region_in[quiet_mask])), 1) if quiet_mask.any() else None,
            "output_median_dbfs": round(float(np.median(quiet_vals)), 1) if quiet_mask.any() else None,
            "output_p10_dbfs": round(float(np.percentile(quiet_vals, 10)), 1) if quiet_mask.any() else None,
            "output_p90_dbfs": round(float(np.percentile(quiet_vals, 90)), 1) if quiet_mask.any() else None,
            "within_minus28_to_minus20": int(np.sum((quiet_vals >= -28.0) & (quiet_vals <= -20.0))) if quiet_mask.any() else 0,
            "gain_median_db": round(float(np.median(gains[i0:i1][quiet_mask])), 1) if quiet_mask.any() else None,
        },
        "silence_input_le_minus90": {
            "frames": int(np.sum(silence_mask)),
            "input_median_dbfs": round(float(np.median(region_in[silence_mask])), 1) if silence_mask.any() else None,
            "output_median_dbfs": round(float(np.median(silence_vals)), 1) if silence_mask.any() else None,
            "output_max_dbfs": round(float(np.max(silence_vals)), 1) if silence_mask.any() else None,
            "lifted_frames": int(np.sum(silence_vals > region_in[silence_mask] + 0.1)) if silence_mask.any() else 0,
        },
        "noise_gate_exactness": {
            "frames_input_le_minus66": int(np.sum(global_noise_mask)),
            "unchanged_exactly": noise_equal,
            "max_abs_diff": float(np.max(np.abs(y[global_noise_mask] - x[global_noise_mask]))) if global_noise_mask.any() else 0.0,
        },
        "output_peak_abs_region": round(float(np.max(np.abs(y[i0:i1]))), 4),
    }
    q = report["quiet_input_minus55_to_minus45"]
    s = report["silence_input_le_minus90"]
    report["pass"] = bool(
        q["frames"] > 0
        and q["output_median_dbfs"] is not None
        and -28.0 <= q["output_median_dbfs"] <= -20.0
        and s["lifted_frames"] == 0
        and noise_equal
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, default=DEFAULT_WAV)
    ap.add_argument("--start", type=float, default=540.0)
    ap.add_argument("--end", type=float, default=560.0)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "input_agc_report.json")
    args = ap.parse_args()
    report = analyze(args.wav, args.start, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
