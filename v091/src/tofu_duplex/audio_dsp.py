"""Deterministic 16kHz audio DSP shared by runtime inference and the ML venvs (the data synthesis lives in scripts/synth_dsp.py).

Zero scipy dependency so the identical implementation runs in both runtime and ML venvs.
Guarantees 0% digital-zero samples before Gemma 4's per-frame input norm (640 samples, eps=1e-6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
FRAME_SAMPLES = 640        # 40 ms @ 16 kHz (25 audio tokens/s)
TICK_FRAMES = 6            # 240 ms probe tick
LOOKBACK_FRAMES = 12       # 480 ms IDLE lookback retention
TARGET_RMS = 0.1           # -20 dBFS nominal active speech level
COMFORT_FLOOR_RMS = 1.2e-3 # ~ -58 dBFS deterministic non-zero floor


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono or multi-channel audio array to 16 kHz float32."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1).astype(np.float32)
    if x.size == 0 or sr == SAMPLE_RATE:
        return x.reshape(-1).astype(np.float32)
    n_out = max(1, int(round(x.size * SAMPLE_RATE / sr)))
    if x.size == 1:
        return np.full(n_out, float(x[0]), dtype=np.float32)
    spec = np.fft.rfft(x.astype(np.float64))
    m_out = n_out // 2 + 1
    spec_out = np.zeros(m_out, dtype=np.complex128)
    k = min(spec.size, m_out)
    spec_out[:k] = spec[:k]
    out = np.fft.irfft(spec_out, n=n_out) * (n_out / float(x.size))
    return out.astype(np.float32)


def read_wav_16k(path: str | Path) -> np.ndarray:
    """Load any WAV/FLAC readable by soundfile as 16 kHz mono float32."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return resample_to_16k(data, int(sr))


def save_wav_f32(path: str | Path, wav: np.ndarray) -> None:
    """Write 16 kHz mono 32-bit float WAV (preserves non-zero comfort floor without PCM16 quantization zeros)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(wav, -1.0, 1.0).astype(np.float32), SAMPLE_RATE, subtype="FLOAT")


def save_wav_pcm16(path: str | Path, wav: np.ndarray) -> None:
    """Write 16 kHz mono 16-bit PCM WAV for browser and external player auditioning."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(wav, -1.0, 1.0).astype(np.float32), SAMPLE_RATE, subtype="PCM_16")


def digital_zero_ratio(wav: np.ndarray) -> float:
    x = np.asarray(wav)
    return float(np.mean(x == 0.0)) if x.size else 1.0


def active_rms(wav: np.ndarray, eps: float = 1e-8) -> float:
    x = np.asarray(wav, dtype=np.float64)
    nz = x[np.abs(x) > eps]
    if nz.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(nz * nz)))


def normalize_rms(wav: np.ndarray, target_rms: float) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    cur = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0
    if cur < 1e-8:
        return x
    return (x * (float(target_rms) / cur)).astype(np.float32)


def _colored_noise(n: int, exponent: float, min_hz: float, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        v = float(rng.standard_normal(1)[0])
        return np.array([1.0 if v >= 0 else -1.0], dtype=np.float32)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = np.zeros_like(freqs)
    nz = freqs > 0.0
    scale[nz] = 1.0 / (np.maximum(freqs[nz], min_hz) ** exponent)
    out = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    std = float(np.std(out))
    return (out / max(std, 1e-6)).astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return _colored_noise(n, exponent=0.5, min_hz=20.0, rng=rng)


def brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return _colored_noise(n, exponent=1.0, min_hz=25.0, rng=rng)


def band_limit(wav: np.ndarray, hp_hz: float, lp_hz: float) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.size <= 1:
        return x
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
    hp = 1.0 / np.sqrt(1.0 + (float(hp_hz) / np.maximum(freqs, 1.0)) ** 4)
    hp[freqs == 0.0] = 0.0
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(float(lp_hz), 80.0)) ** 4)
    return np.fft.irfft(spec * hp * lp, n=x.size).astype(np.float32)


def apply_synth_rir(wav: np.ndarray, rt60_s: float, wet: float, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.size <= 1 or wet <= 0.0:
        return x
    rt60 = float(np.clip(rt60_s, 0.10, 0.30))
    rir_len = max(int(SAMPLE_RATE * rt60), 64)
    t = np.arange(rir_len, dtype=np.float32) / SAMPLE_RATE
    decay = np.exp(-6.9078 * t / rt60)
    rir = rng.standard_normal(rir_len).astype(np.float32) * decay
    rir[0] = 1.0
    rir /= max(float(np.sqrt(np.sum(rir * rir))), 1e-6)
    n_fft = 1 << int(np.ceil(np.log2(x.size + rir_len)))
    wet_sig = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[: x.size]
    return ((1.0 - float(wet)) * x + float(wet) * wet_sig.astype(np.float32)).astype(np.float32)


def generate_room_tone_bed(
    n: int,
    ref_rms: float,
    snr_db: float,
    lp_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    clamped_snr = float(np.clip(snr_db, 18.0, 40.0))
    mix = float(rng.uniform(0.55, 0.85))
    bed = mix * pink_noise(n, rng) + (1.0 - mix) * brown_noise(n, rng)
    bed = band_limit(bed, 55.0, lp_hz)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    mod_hz = float(rng.uniform(0.15, 0.60))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    bed *= (1.0 + 0.06 * np.sin(2.0 * np.pi * mod_hz * t + phase)).astype(np.float32)
    noise_rms = max(float(ref_rms) / (10.0 ** (clamped_snr / 20.0)), 5e-4)
    return normalize_rms(bed, noise_rms)


def ensure_comfort_floor(
    wav: np.ndarray,
    rng: np.random.Generator | None = None,
    floor_rms: float = COMFORT_FLOOR_RMS,
) -> np.ndarray:
    """Add deterministic low-level comfort noise and replace any exact 0.0 samples."""
    x = np.asarray(wav, dtype=np.float32).copy()
    if x.size == 0:
        return x
    r = rng if rng is not None else np.random.default_rng(17)
    floor = normalize_rms(band_limit(pink_noise(x.size, r), 80.0, 4800.0), floor_rms)
    out = np.clip(x + floor, -1.0, 1.0).astype(np.float32)
    zeros = out == 0.0
    if np.any(zeros):
        signs = r.choice(np.array([-1.0, 1.0], dtype=np.float32), size=int(np.sum(zeros)))
        out[zeros] = signs * np.float32(1e-6)
    return out


def micro_fade_tail(wav: np.ndarray, fade_ms: float = 3.0) -> np.ndarray:
    """Apply a tiny 3ms cosine tail ramp on mid-utterance hard cuts to avoid step-click artifacts."""
    x = np.asarray(wav, dtype=np.float32)
    n = min(int(round(SAMPLE_RATE * fade_ms / 1000.0)), x.size // 4)
    if n <= 1:
        return x
    out = x.copy()
    ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    out[-n:] *= ramp
    return out


def find_speech_bounds(wav: np.ndarray, frame_ms: float = 10.0, rel_db: float = -35.0) -> tuple[int, int]:
    """Return sample `[start, end)` containing speech frames above `p95 + rel_db`."""
    x = np.asarray(wav, dtype=np.float32)
    hop = max(1, int(round(SAMPLE_RATE * frame_ms / 1000.0)))
    n = x.size // hop
    if n == 0:
        return 0, x.size
    fr = np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = float(np.percentile(fr, 95))
    if ref < 1e-6:
        return 0, 0
    act = np.where(fr >= ref * (10.0 ** (rel_db / 20.0)))[0]
    if act.size == 0:
        return 0, 0
    return int(act[0] * hop), int((act[-1] + 1) * hop)


def trim_to_speech(wav: np.ndarray, margin_ms: float = 20.0, rel_db: float = -35.0) -> np.ndarray:
    s, e = find_speech_bounds(wav, rel_db=rel_db)
    if e <= s:
        return wav.astype(np.float32)
    m = int(round(SAMPLE_RATE * margin_ms / 1000.0))
    return wav[max(0, s - m) : min(wav.size, e + m)].astype(np.float32)
