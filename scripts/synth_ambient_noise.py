"""Synthesize diverse non-speech ambient and impulse audio for Protocol v3 ACT_IDLE.

Why this exists:
- Gemma 4 AudioEncoder applies RMSNorm(640, eps=1e-6) on raw audio features,
  scaling quiet room tone (RMS ~ 0.001) up to unit magnitude.
- Protocol v3 requires ACT_IDLE negatives across digital silence, ultra-quiet
  room tone, steady HVAC/pink noise, clock ticks, keyboard/mouse bursts,
  paper rustle, desk thumps, and non-lexical organic breaths/coughs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import wave

import numpy as np

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class NoiseCategorySpec:
    name: str
    weight: float
    rms_min: float
    rms_max: float
    dur_min: float
    dur_max: float


CATEGORY_SPECS: tuple[NoiseCategorySpec, ...] = (
    NoiseCategorySpec("pure_silence", 0.08, 0.0, 0.0, 0.8, 5.0),
    NoiseCategorySpec("quiet_room_tone", 0.22, 0.0005, 0.0025, 0.8, 6.0),
    NoiseCategorySpec("hvac_hum_pink", 0.16, 0.0020, 0.0150, 1.0, 6.0),
    NoiseCategorySpec("white_brown_mic", 0.10, 0.0015, 0.0120, 0.8, 5.0),
    NoiseCategorySpec("clock_ticks", 0.12, 0.0015, 0.0180, 1.2, 6.0),
    NoiseCategorySpec("keyboard_mouse", 0.12, 0.0030, 0.0350, 0.8, 5.0),
    NoiseCategorySpec("paper_rustle", 0.08, 0.0030, 0.0300, 0.8, 4.5),
    NoiseCategorySpec("desk_thump", 0.06, 0.0050, 0.0500, 0.7, 4.0),
    NoiseCategorySpec("breath_cough_nonverbal", 0.06, 0.0030, 0.0400, 0.7, 4.0),
)


def _pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """1/f-shaped broadband noise generated in frequency domain."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.sqrt(np.maximum(freqs[nz], 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    std = float(np.std(pink))
    return pink / max(std, 1e-6)


def _band_shaped_noise(
    n_samples: int,
    rng: np.random.Generator,
    low_hz: float,
    high_hz: float,
) -> np.ndarray:
    """Smoothly band-shaped Gaussian noise via FFT."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    hp = 1.0 / np.sqrt(1.0 + (low_hz / np.maximum(freqs, 1.0)) ** 4)
    hp[freqs == 0] = 0.0
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(high_hz, 50.0)) ** 4)
    out = np.fft.irfft(spec * hp * lp, n=n_samples).astype(np.float32)
    std = float(np.std(out))
    return out / max(std, 1e-6)


def _apply_fade_edges(wav: np.ndarray, fade_ms: float = 15.0) -> np.ndarray:
    fade_n = min(int(SAMPLE_RATE * fade_ms / 1000.0), len(wav) // 4)
    if fade_n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    out[:fade_n] *= ramp
    out[-fade_n:] *= ramp[::-1]
    return out


def _normalize_rms(wav: np.ndarray, target_rms: float) -> np.ndarray:
    if target_rms <= 0.0 or len(wav) == 0:
        return np.zeros_like(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return np.zeros_like(wav, dtype=np.float32)
    scaled = wav * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.92:
        scaled = np.tanh(scaled / 0.92) * 0.92
    return scaled.astype(np.float32)


def _synth_waveform(
    category: str,
    n_samples: int,
    target_rms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if category == "pure_silence" or target_rms <= 0.0:
        return np.zeros(n_samples, dtype=np.float32)

    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE

    if category == "quiet_room_tone":
        base = 0.75 * _pink_noise(n_samples, rng) + 0.25 * _band_shaped_noise(
            n_samples, rng, 40.0, 1200.0
        )
        mains_hz = float(rng.choice([50.0, 60.0]))
        hum = 0.12 * np.sin(
            2.0 * math.pi * mains_hz * t + float(rng.uniform(0, 2 * math.pi))
        )
        mod = 1.0 + 0.12 * np.sin(
            2.0 * math.pi * float(rng.uniform(0.15, 0.7)) * t
            + float(rng.uniform(0, 2 * math.pi))
        )
        wav = (base + hum.astype(np.float32)) * mod.astype(np.float32)
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    if category == "hvac_hum_pink":
        rumble = _band_shaped_noise(
            n_samples, rng, float(rng.uniform(35, 70)), float(rng.uniform(160, 420))
        )
        pink = _pink_noise(n_samples, rng)
        f0 = float(rng.choice([50.0, 60.0])) * float(rng.uniform(0.98, 1.02))
        hum = (
            0.35 * np.sin(2.0 * math.pi * f0 * t + float(rng.uniform(0, 6.28)))
            + 0.18 * np.sin(2.0 * math.pi * 2.0 * f0 * t + float(rng.uniform(0, 6.28)))
            + 0.08 * np.sin(2.0 * math.pi * 3.0 * f0 * t + float(rng.uniform(0, 6.28)))
        ).astype(np.float32)
        wav = 0.55 * rumble + 0.45 * pink + hum
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    if category == "white_brown_mic":
        white = rng.standard_normal(n_samples).astype(np.float32)
        brown = np.cumsum(rng.standard_normal(n_samples)).astype(np.float32)
        brown -= np.mean(brown)
        brown /= max(float(np.std(brown)), 1e-6)
        alpha = float(rng.uniform(0.2, 0.8))
        wav = alpha * white + (1.0 - alpha) * brown
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    if category == "clock_ticks":
        # Varied frequencies & intervals distinct from any held-out recording.
        bg = 0.18 * _pink_noise(n_samples, rng)
        rate_hz = float(rng.choice([0.5, 0.8, 1.0, 1.25, 1.6, 2.0]))
        interval = int(SAMPLE_RATE / rate_hz)
        offset = int(rng.integers(0, max(1, interval)))
        idx = offset
        parity = 0
        clicks = np.zeros(n_samples, dtype=np.float32)
        while idx < n_samples - 32:
            jitter = int(rng.integers(-max(1, interval // 40), max(2, interval // 40)))
            pos = max(0, min(n_samples - 32, idx + jitter))
            len_t = int(rng.integers(80, 260))
            end = min(n_samples, pos + len_t)
            local_t = np.arange(end - pos, dtype=np.float32) / SAMPLE_RATE
            freq = float(rng.uniform(750.0, 2600.0)) * (
                1.0 if parity % 2 == 0 else float(rng.uniform(0.75, 0.95))
            )
            decay = float(rng.uniform(80.0, 220.0))
            burst = (
                np.exp(-decay * local_t)
                * (
                    0.7 * np.sin(2.0 * math.pi * freq * local_t)
                    + 0.3 * rng.standard_normal(len(local_t))
                )
            ).astype(np.float32)
            clicks[pos:end] += burst * float(rng.uniform(0.7, 1.2))
            idx += interval
            parity += 1
        wav = bg + clicks
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    if category == "keyboard_mouse":
        bg = 0.10 * _pink_noise(n_samples, rng)
        events = np.zeros(n_samples, dtype=np.float32)
        n_bursts = int(rng.integers(1, max(2, n_samples // 12000 + 2)))
        for _ in range(n_bursts):
            b_start = int(rng.integers(0, max(1, n_samples - 1600)))
            k_count = int(rng.integers(2, 10))
            cursor = b_start
            for _k in range(k_count):
                if cursor >= n_samples - 64:
                    break
                dur_s = int(rng.integers(96, 360))
                end = min(n_samples, cursor + dur_s)
                lt = np.arange(end - cursor, dtype=np.float32) / SAMPLE_RATE
                f1 = float(rng.uniform(800.0, 3800.0))
                f2 = float(rng.uniform(220.0, 620.0))
                tap = np.exp(-float(rng.uniform(90.0, 260.0)) * lt) * (
                    0.55 * np.sin(2.0 * math.pi * f1 * lt)
                    + 0.30 * np.sin(2.0 * math.pi * f2 * lt)
                    + 0.45 * rng.standard_normal(len(lt))
                )
                events[cursor:end] += tap.astype(np.float32) * float(
                    rng.uniform(0.5, 1.3)
                )
                cursor += int(rng.integers(900, 3800))
        wav = bg + events
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    if category == "paper_rustle":
        bg = 0.12 * _pink_noise(n_samples, rng)
        rustle = _band_shaped_noise(
            n_samples, rng, float(rng.uniform(700.0, 1400.0)), float(rng.uniform(4200.0, 6800.0))
        )
        env = np.zeros(n_samples, dtype=np.float32)
        n_swells = int(rng.integers(1, 5))
        for _ in range(n_swells):
            c = int(rng.integers(1600, max(1601, n_samples - 1600)))
            w = float(rng.integers(1400, 6500))
            idx = np.arange(n_samples, dtype=np.float32)
            env += float(rng.uniform(0.4, 1.2)) * np.exp(-0.5 * ((idx - c) / w) ** 2)
        wav = bg + rustle * env
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    if category == "desk_thump":
        bg = 0.12 * _pink_noise(n_samples, rng)
        thumps = np.zeros(n_samples, dtype=np.float32)
        n_hits = int(rng.integers(1, 4))
        for _ in range(n_hits):
            pos = int(rng.integers(800, max(801, n_samples - 2400)))
            dur_s = min(n_samples - pos, int(rng.integers(1200, 3600)))
            lt = np.arange(dur_s, dtype=np.float32) / SAMPLE_RATE
            f0 = float(rng.uniform(45.0, 145.0))
            hit = np.exp(-float(rng.uniform(18.0, 48.0)) * lt) * (
                np.sin(2.0 * math.pi * f0 * lt)
                + 0.3 * np.sin(2.0 * math.pi * 1.9 * f0 * lt)
                + 0.25 * rng.standard_normal(dur_s)
            )
            thumps[pos : pos + dur_s] += hit.astype(np.float32) * float(
                rng.uniform(0.6, 1.2)
            )
        wav = bg + thumps
        return _normalize_rms(_apply_fade_edges(wav), target_rms)

    # breath_cough_nonverbal: non-lexical breath swells, sniff, or dry thump/cough
    bg = 0.10 * _pink_noise(n_samples, rng)
    raw = _band_shaped_noise(
        n_samples, rng, float(rng.uniform(180.0, 360.0)), float(rng.uniform(1200.0, 2600.0))
    )
    env = np.zeros(n_samples, dtype=np.float32)
    n_bursts = int(rng.integers(1, 4))
    for _ in range(n_bursts):
        c = int(rng.integers(1600, max(1601, n_samples - 1600)))
        w = float(rng.integers(600, 4200))
        idx = np.arange(n_samples, dtype=np.float32)
        env += float(rng.uniform(0.5, 1.3)) * np.exp(-0.5 * ((idx - c) / w) ** 2)
    wav = bg + raw * env
    return _normalize_rms(_apply_fade_edges(wav), target_rms)


def _write_wav_pcm16(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _sample_category(rng: np.random.Generator) -> NoiseCategorySpec:
    weights = np.array([c.weight for c in CATEGORY_SPECS], dtype=np.float64)
    weights /= weights.sum()
    idx = int(rng.choice(len(CATEGORY_SPECS), p=weights))
    return CATEGORY_SPECS[idx]


def generate_split(
    *,
    split: str,
    count: int,
    out_dir: Path,
    repo_root: Path,
    seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(count):
        spec = CATEGORY_SPECS[idx % len(CATEGORY_SPECS)] if idx < len(CATEGORY_SPECS) else _sample_category(rng)
        dur_s = float(rng.uniform(spec.dur_min, spec.dur_max))
        n_samples = max(int(SAMPLE_RATE * dur_s), int(0.6 * SAMPLE_RATE))
        if spec.rms_max <= 0.0:
            target_rms = 0.0
        else:
            # Log-uniform across RMS range so ultra-quiet 0.0005..0.002 is well covered.
            target_rms = float(
                np.exp(rng.uniform(math.log(spec.rms_min), math.log(spec.rms_max)))
            )

        wav = _synth_waveform(spec.name, n_samples, target_rms, rng)
        wav_path = split_dir / f"ambient_{split}_{idx:04d}.wav"
        _write_wav_pcm16(wav_path, wav)

        actual_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if len(wav) else 0.0
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        try:
            rel_path = wav_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_path = wav_path.as_posix()

        records.append(
            {
                "split": split,
                "id": f"ambient_{split}_{idx:04d}",
                "category": spec.name,
                "audio_path": rel_path,
                "duration_s": round(len(wav) / SAMPLE_RATE, 3),
                "rms": round(actual_rms, 6),
                "peak": round(peak, 6),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize ambient non-speech WAVs for v0.7 ACT_IDLE.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/audio/ambient_v07"))
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--eval-count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    repo_root = Path.cwd()
    train_recs = generate_split(
        split="train",
        count=args.train_count,
        out_dir=args.out_dir,
        repo_root=repo_root,
        seed=args.seed,
    )
    eval_recs = generate_split(
        split="eval",
        count=args.eval_count,
        out_dir=args.out_dir,
        repo_root=repo_root,
        seed=args.seed + 100003,
    )
    all_recs = train_recs + eval_recs
    manifest_path = args.out_dir / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in all_recs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "out_dir": args.out_dir.as_posix(),
                "train_count": len(train_recs),
                "eval_count": len(eval_recs),
                "manifest": manifest_path.as_posix(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
