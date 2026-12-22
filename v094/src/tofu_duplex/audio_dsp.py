"""Shared deterministic 16kHz audio DSP for dataset generation and runtime inference.

Zero scipy dependency so the identical implementation runs in both runtime and ML venvs.
Guarantees 0% digital-zero samples before Gemma 4's per-frame RMSNorm(640, eps=1e-6).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Any
import wave

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
FRAME_SAMPLES = 640        # 40 ms @ 16 kHz (25 audio tokens/s)
TICK_FRAMES = 6            # 240 ms probe tick
LOOKBACK_FRAMES = 12       # 480 ms IDLE lookback retention
TARGET_RMS = 0.1           # -20 dBFS nominal active speech level
COMFORT_FLOOR_RMS = 1.2e-3 # ~ -58 dBFS deterministic non-zero floor


@dataclass(frozen=True)
class AcousticProfile:
    snr_db: float
    rt60_s: float
    wet: float
    hp_hz: float
    lp_hz: float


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


def measure_trailing_silence_ms(wav: np.ndarray, frame_ms: float = 10.0, rel_db: float = -10.0) -> float:
    """Measure trailing low-energy tail relative to utterance p95 RMS (matches audit threshold)."""
    x = np.asarray(wav, dtype=np.float32)
    hop = max(1, int(round(SAMPLE_RATE * frame_ms / 1000.0)))
    n = x.size // hop
    if n == 0:
        return 0.0
    fr = np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = float(np.percentile(fr, 95))
    if ref < 1e-6:
        return float(n * frame_ms)
    low = fr < ref * (10.0 ** (rel_db / 20.0))
    k = 0
    for is_low in low[::-1]:
        if not is_low:
            break
        k += 1
    return float(k * frame_ms)


def pick_acoustic_profile(rng: np.random.Generator) -> AcousticProfile:
    """Sample acoustic degradation independently of class label to prevent shortcut leaks."""
    return AcousticProfile(
        snr_db=float(rng.uniform(20.0, 38.0)),
        rt60_s=float(rng.uniform(0.10, 0.30)),
        wet=float(rng.uniform(0.08, 0.22)),
        hp_hz=float(rng.uniform(95.0, 150.0)),
        lp_hz=float(rng.uniform(5200.0, 7000.0)),
    )


def _apply_bleed(
    y: np.ndarray,
    ai_bleed_16k: np.ndarray | None,
    bleed_db: float | None,
    bleed_delay_ms: float | None,
) -> np.ndarray:
    if ai_bleed_16k is None or ai_bleed_16k.size == 0 or bleed_db is None:
        return y
    delay = max(0, int(round(SAMPLE_RATE * (bleed_delay_ms or 30.0) / 1000.0)))
    ai = ai_bleed_16k.astype(np.float32)
    cur_rms = active_rms(ai)
    if cur_rms < 1e-6:
        return y
    target_bleed_rms = TARGET_RMS * (10.0 ** (float(bleed_db) / 20.0))
    ai_scaled = ai * (target_bleed_rms / cur_rms)
    out = y.copy()
    usable = min(ai_scaled.size, max(0, out.size - delay))
    if usable > 0:
        out[delay : delay + usable] += ai_scaled[:usable]
    return out


def _gate_mask(n_total: int, active_start: int, active_end: int) -> np.ndarray:
    mask = np.zeros(n_total, dtype=np.float32)
    pre = max(0, active_start - int(round(0.03 * SAMPLE_RATE)))
    post = min(n_total, active_end + int(round(0.04 * SAMPLE_RATE)))
    if post <= pre:
        return mask
    mask[pre:post] = 1.0
    ramp_n = min(int(round(0.015 * SAMPLE_RATE)), (post - pre) // 2)
    if ramp_n > 1:
        r = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_n, dtype=np.float32)))
        mask[pre : pre + ramp_n] = r
        mask[post - ramp_n : post] = r[::-1]
    return mask


def render_point_audio(
    speech_16k: np.ndarray,
    lead_in_ms: float,
    pause_ms: float,
    rng: np.random.Generator,
    profile: AcousticProfile | None = None,
    hard_gate: bool = False,
    ai_bleed_16k: np.ndarray | None = None,
    bleed_db: float | None = None,
    bleed_delay_ms: float | None = None,
    skip_degradation: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one training/evaluation clip with matched lead-in, RIR, room tone, and non-zero comfort floor."""
    prof = profile or pick_acoustic_profile(rng)
    dry = speech_16k.astype(np.float32)
    rms = active_rms(dry)
    if rms > 1e-6:
        dry = np.clip(dry * (TARGET_RMS / rms), -1.0, 1.0).astype(np.float32)

    dry_len = dry.size
    pause_samples = max(0, int(round(SAMPLE_RATE * max(0.0, float(pause_ms)) / 1000.0)))
    if skip_degradation:
        if pause_samples == 0:
            seg = micro_fade_tail(dry, fade_ms=3.0)
        else:
            seg = np.concatenate([dry, np.zeros(pause_samples, dtype=np.float32)])
        added_pause_samples = pause_samples
        speech_end_in_seg = dry_len
    elif pause_samples == 0:
        # Cut mid-utterance at the exact target boundary so RIR tail does not create artificial pause.
        wet_speech = apply_synth_rir(band_limit(dry, prof.hp_hz, prof.lp_hz), prof.rt60_s, prof.wet, rng)
        wet_speech = micro_fade_tail(wet_speech[:dry_len], fade_ms=3.0)
        added_pause_samples = 0
        speech_end_in_seg = wet_speech.size
        seg = wet_speech
    else:
        # Preserve the entire `dry` speech (including quiet -15..-25dB Japanese endings); never re-chop.
        # Subtract any pre-existing <-26dB tail from added pause so trailing silence never double-stacks.
        tail_buf = max(pause_samples + int(0.4 * SAMPLE_RATE), int(0.5 * SAMPLE_RATE))
        padded = np.concatenate([dry, np.zeros(tail_buf, dtype=np.float32)])
        wet_full = apply_synth_rir(band_limit(padded, prof.hp_hz, prof.lp_hz), prof.rt60_s, prof.wet, rng)
        existing_tail_samples = int(
            round(measure_trailing_silence_ms(wet_full[:dry_len], frame_ms=10.0, rel_db=-26.0) * SAMPLE_RATE / 1000.0)
        )
        added_pause_samples = max(0, pause_samples - existing_tail_samples)
        need_len = dry_len + added_pause_samples
        if wet_full.size < need_len:
            wet_full = np.concatenate([wet_full, np.zeros(need_len - wet_full.size, dtype=np.float32)])
        seg = wet_full[:need_len]
        speech_end_in_seg = max(0, dry_len - existing_tail_samples)

    lead_samples = max(0, int(round(SAMPLE_RATE * max(0.0, float(lead_in_ms)) / 1000.0)))
    y = np.concatenate([np.zeros(lead_samples, dtype=np.float32), seg])
    bed = generate_room_tone_bed(y.size, TARGET_RMS, prof.snr_db, prof.lp_hz, rng)
    if skip_degradation:
        # Input already contains baked room-tone during speech; only fill added lead/tail outside speech.
        if hard_gate:
            bed = np.zeros_like(bed)
        else:
            bed = bed * (1.0 - _gate_mask(y.size, lead_samples, lead_samples + speech_end_in_seg))
    elif hard_gate:
        bed = bed * _gate_mask(y.size, lead_samples, lead_samples + speech_end_in_seg)
    y = y + bed
    y = _apply_bleed(y, ai_bleed_16k, bleed_db, bleed_delay_ms)
    y = ensure_comfort_floor(y, rng)

    measured_pause = measure_trailing_silence_ms(y)
    meta = {
        "snr_db": round(prof.snr_db, 2),
        "rt60_s": round(prof.rt60_s, 3),
        "wet": round(prof.wet, 3),
        "hp_hz": round(prof.hp_hz, 1),
        "lp_hz": round(prof.lp_hz, 1),
        "lead_in_ms": round(lead_samples * 1000.0 / SAMPLE_RATE, 1),
        "target_pause_ms": round(float(pause_ms), 1),
        "added_pause_ms": round(added_pause_samples * 1000.0 / SAMPLE_RATE, 1),
        "measured_pause_ms": round(measured_pause, 1),
        "hard_gate": bool(hard_gate),
        "skip_degradation": bool(skip_degradation),
        "ai_bleed_db": round(float(bleed_db), 1) if (ai_bleed_16k is not None and bleed_db is not None) else None,
        "digital_zero_ratio": digital_zero_ratio(y),
        "total_ms": round(y.size * 1000.0 / SAMPLE_RATE, 1),
    }
    return y, meta


def render_idle_audio(
    duration_sec: float,
    rng: np.random.Generator,
    profile: AcousticProfile | None = None,
    hard_gate: bool = False,
    transient_click: bool = False,
    ai_bleed_16k: np.ndarray | None = None,
    bleed_db: float | None = None,
    bleed_delay_ms: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render non-speech ambient, transient-click, or Discord hard-gated idle clip."""
    prof = profile or pick_acoustic_profile(rng)
    n = max(FRAME_SAMPLES, int(round(duration_sec * SAMPLE_RATE)))
    if hard_gate:
        y = np.zeros(n, dtype=np.float32)
    else:
        y = generate_room_tone_bed(n, TARGET_RMS, prof.snr_db, prof.lp_hz, rng)

    if transient_click and n > 800:
        # Short percussive keyboard/mouse click transient (never long enough to be speech)
        pos = int(rng.integers(200, n - 400))
        click_len = int(rng.integers(48, 160))
        t = np.arange(click_len, dtype=np.float32) / SAMPLE_RATE
        click = rng.standard_normal(click_len).astype(np.float32) * np.exp(-t / 0.002)
        click = band_limit(click, 400.0, prof.lp_hz) * float(rng.uniform(0.02, 0.08))
        y[pos : pos + click_len] += click

    y = _apply_bleed(y, ai_bleed_16k, bleed_db, bleed_delay_ms)
    y = ensure_comfort_floor(y, rng)
    meta = {
        "snr_db": round(prof.snr_db, 2),
        "rt60_s": round(prof.rt60_s, 3),
        "wet": round(prof.wet, 3),
        "hp_hz": round(prof.hp_hz, 1),
        "lp_hz": round(prof.lp_hz, 1),
        "lead_in_ms": 0.0,
        "target_pause_ms": round(duration_sec * 1000.0, 1),
        "measured_pause_ms": round(duration_sec * 1000.0, 1),
        "hard_gate": bool(hard_gate),
        "transient_click": bool(transient_click),
        "ai_bleed_db": round(float(bleed_db), 1) if (ai_bleed_16k is not None and bleed_db is not None) else None,
        "digital_zero_ratio": digital_zero_ratio(y),
        "total_ms": round(y.size * 1000.0 / SAMPLE_RATE, 1),
    }
    return y, meta


def trim_wav_silence(
    wav_bytes: bytes,
    *,
    threshold_dbfs: float = -45.0,
    pre_roll_ms: float = 35.0,
    post_roll_ms: float = 60.0,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 10.0,
) -> bytes:
    """Trim leading and trailing dead air from a PCM16 WAV while preserving soft onsets/tails.

    Irodori-TTS v5 MF routinely pads ~700-1000 ms of leading silence and ~300-2500 ms of trailing
    silence around speech. Cutting dead air down to a short pre/post-roll removes nearly a full
    second of dead latency on every reply and prevents multi-second gaps between clauses.
    """
    if not wav_bytes:
        return wav_bytes
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            nch = w.getnchannels()
            sw = w.getsampwidth()
            sr = w.getframerate()
            nframes = w.getnframes()
            raw = w.readframes(nframes)
    except wave.Error:
        return wav_bytes
    if sw != 2 or sr <= 0 or nframes <= 0:
        return wav_bytes

    pcm16 = np.frombuffer(raw, dtype="<i2")
    if nch > 1:
        frames = pcm16.reshape(-1, nch)
        mono = frames.astype(np.float32).mean(axis=1) / 32768.0
    else:
        frames = pcm16.reshape(-1, 1)
        mono = pcm16.astype(np.float32) / 32768.0

    win = max(1, int(round(sr * 0.010)))  # 10 ms RMS window
    hop = max(1, int(round(sr * 0.005)))  # 5 ms resolution
    if mono.size < win:
        return wav_bytes

    sq = mono.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, mono.size - win + 1, hop)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
    thr = 10.0 ** (float(threshold_dbfs) / 20.0)
    active = np.flatnonzero(rms >= thr)
    if active.size == 0:
        return wav_bytes

    pre_samples = int(round(sr * max(0.0, pre_roll_ms) / 1000.0))
    post_samples = int(round(sr * max(0.0, post_roll_ms) / 1000.0))
    s0 = max(0, int(starts[int(active[0])]) - pre_samples)
    s1 = min(mono.size, int(starts[int(active[-1])]) + win + post_samples)
    if s1 <= s0:
        return wav_bytes

    sliced = frames[s0:s1].astype(np.float32)
    n_out = sliced.shape[0]
    fi = min(n_out // 2, int(round(sr * max(0.0, fade_in_ms) / 1000.0)))
    fo = min(n_out // 2, int(round(sr * max(0.0, fade_out_ms) / 1000.0)))
    if fi > 1 and s0 > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi, dtype=np.float32)))
        sliced[:fi] *= ramp[:, None]
    if fo > 1:
        # Always apply a short cosine fade-out at the end so a tight TTS tail can never pop/click.
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float32)))
        sliced[-fo:] *= ramp[:, None]

    # Gentle headroom guard (-0.7 dBFS) so loud syllables never approach 0 dBFS clipping.
    peak = float(np.max(np.abs(sliced))) if sliced.size else 0.0
    max_amp = 32767.0 * 0.92
    if peak > max_amp:
        sliced *= max_amp / peak

    out16 = np.clip(np.rint(sliced), -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_w:
        out_w.setnchannels(nch)
        out_w.setsampwidth(2)
        out_w.setframerate(sr)
        out_w.writeframes(out16.tobytes())
    return buf.getvalue()


class StreamingAGC:
    """Noise-gated streaming AGC with soft-knee limiter for quiet Discord/mic capture.

    Leaves digital silence / noise floor below `min_voice_dbfs` untouched so room noise is never
    pumped up, while smoothly lifting quiet speech (~-55..-45 dBFS) into the model's nominal
    `-24 dBFS` operating band and soft-limiting loud transients (notification chimes).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        fixed_gain_db: float = 0.0,
        target_dbfs: float = -24.0,
        min_voice_dbfs: float = -66.0,
        max_gain_db: float = 26.0,
        min_gain_db: float = 0.0,
        attack_up: float = 0.35,
        attack_down: float = 0.70,
        ceiling: float = 0.92,
    ) -> None:
        self.enabled = bool(enabled)
        self.fixed_gain_db = float(fixed_gain_db)
        self.target_dbfs = float(target_dbfs)
        self.min_voice_dbfs = float(min_voice_dbfs)
        self.max_gain_db = float(max_gain_db)
        self.min_gain_db = float(min_gain_db)
        self.attack_up = float(attack_up)
        self.attack_down = float(attack_down)
        self.ceiling = float(ceiling)
        # Start near mid-boost when AGC is enabled so the very first quiet syllable isn't missed.
        self._gain_db: float = min(self.max_gain_db, max(self.min_gain_db, 12.0)) if self.enabled else 0.0

    @property
    def current_gain_db(self) -> float:
        return self.fixed_gain_db + (self._gain_db if self.enabled else 0.0)

    def process(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32)
        if x.size == 0:
            return x
        if self.fixed_gain_db != 0.0:
            x = x * float(10.0 ** (self.fixed_gain_db / 20.0))
        if not self.enabled:
            return self._soft_limit(x)

        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        dbfs = 20.0 * math.log10(max(rms, 1e-6))
        if dbfs > self.min_voice_dbfs:
            desired_db = max(self.min_gain_db, min(self.max_gain_db, self.target_dbfs - dbfs))
            alpha = self.attack_down if desired_db < self._gain_db else self.attack_up
            self._gain_db += alpha * (desired_db - self._gain_db)
        else:
            # Pure silence: do not amplify digital noise floor (e.g. -96 dBFS).
            return x

        y = x * float(10.0 ** (self._gain_db / 20.0))
        return self._soft_limit(y)

    def _soft_limit(self, x: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak <= self.ceiling * 0.9:
            return x
        knee = self.ceiling * 0.85
        scale = max(1e-6, self.ceiling - knee)
        mag = np.abs(x)
        over = mag > knee
        if not np.any(over):
            return x
        y = x.copy()
        y[over] = np.sign(x[over]) * (knee + scale * np.tanh((mag[over] - knee) / scale))
        return y.astype(np.float32, copy=False)
