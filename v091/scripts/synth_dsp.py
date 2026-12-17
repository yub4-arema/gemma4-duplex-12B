"""Data synthesis for the evaluation clips: a point of speech with a lead-in and a tail, in a room with noise.

Moved out of src/tofu_duplex/audio_dsp.py: it measures levels and tails to make test audio, and the runtime
never calls it (the model's decisions do not read the level of the sound).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tofu_duplex.audio_dsp import (  # noqa: E402
    FRAME_SAMPLES,
    SAMPLE_RATE,
    TARGET_RMS,
    active_rms,
    apply_synth_rir,
    band_limit,
    digital_zero_ratio,
    ensure_comfort_floor,
    generate_room_tone_bed,
    micro_fade_tail,
)


@dataclass(frozen=True)
class AcousticProfile:
    snr_db: float
    rt60_s: float
    wet: float
    hp_hz: float
    lp_hz: float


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
