"""Clean-room v0.8 acoustic DSP, symmetric TTS edge masking, continuous room-tone bed,
light RIR (100-300ms), channel/AGC degradation, and playback-only yield fade (16kHz mono).

Rev.2 Adversarial Audit Rules:
- Zero Shadow VAD: No runtime speech-endpoint VAD or hysteresis.
- Symmetric edge processing across ACT_SPEAK and ACT_LISTEN with randomized -45 to -30 dB
  threshold and 20-50 ms margin, mandatory after mid-utterance slicing as well.
- Mandatory continuous room-tone bed (SNR 15-35 dB) + light RIR (RT60 100-300 ms).
- Interruption yield fade-out (40-80 ms cosine) is STRICTLY playback/demo-only
  (`apply_playback_yield_fade`) and MUST NEVER be baked into training WAVs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

SR = 16000


@dataclass(frozen=True)
class AcousticProfile:
    name: str
    hp_hz: float
    lp_hz: float
    rt60_s: float
    wet: float
    noise_rms: float
    rt60_ms_range: tuple[float, float] = (100.0, 300.0)
    snr_db_range: tuple[float, float] = (15.0, 35.0)
    degradation: str = "webrtc_like"


PROFILES: dict[str, AcousticProfile] = {
    "headset_clean": AcousticProfile(
        "headset_clean", 95.0, 7000.0, 0.12, 0.10, 0.0022, (100.0, 160.0), (25.0, 35.0), "mild_agc"
    ),
    "laptop_room": AcousticProfile(
        "laptop_room", 130.0, 5800.0, 0.20, 0.18, 0.0050, (140.0, 240.0), (18.0, 30.0), "webrtc_like"
    ),
    "living_room_far": AcousticProfile(
        "living_room_far", 150.0, 5200.0, 0.26, 0.25, 0.0080, (200.0, 300.0), (15.0, 26.0), "webrtc_like"
    ),
    "distant_room": AcousticProfile(
        "distant_room", 150.0, 5000.0, 0.28, 0.28, 0.0085, (200.0, 300.0), (15.0, 25.0), "webrtc_like"
    ),
    "voip_compressed": AcousticProfile(
        "voip_compressed", 260.0, 3800.0, 0.15, 0.14, 0.0042, (100.0, 200.0), (16.0, 28.0), "voip_mulaw"
    ),
    "discord_call": AcousticProfile(
        "discord_call", 280.0, 3800.0, 0.14, 0.12, 0.0040, (100.0, 190.0), (16.0, 28.0), "voip_mulaw"
    ),
}


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.sqrt(np.maximum(freqs[nz], 20.0))
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    std = float(np.std(out))
    return out / max(std, 1e-6)


def brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.maximum(freqs[nz], 25.0)
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    std = float(np.std(out))
    return out / max(std, 1e-6)


def generate_room_tone_bed(
    n: int,
    target_speech_rms: float,
    snr_db: float,
    profile: AcousticProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a continuous room-tone bed calibrated to SNR 15-35 dB (zero digital-zero frames)."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    clamped_snr = float(np.clip(snr_db, 15.0, 35.0))
    p = pink_noise(n, rng)
    b = brown_noise(n, rng)
    mix_ratio = float(rng.uniform(0.55, 0.85))
    bed = mix_ratio * p + (1.0 - mix_ratio) * b
    bed = band_limit(bed, 55.0, profile.lp_hz)
    # Subtle slow room-tone amplitude modulation (HVAC / ambient drift)
    t = np.arange(n, dtype=np.float32) / SR
    mod_hz = float(rng.uniform(0.15, 0.6))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    bed *= (1.0 + 0.06 * np.sin(2.0 * np.pi * mod_hz * t + phase)).astype(np.float32)
    noise_rms = target_speech_rms / (10.0 ** (clamped_snr / 20.0))
    noise_rms = max(noise_rms, 0.0005)
    return normalize_rms(bed, noise_rms)


def band_limit(wav: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    if wav.size == 0:
        return wav.astype(np.float32)
    spec = np.fft.rfft(wav.astype(np.float64))
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / SR)
    hp = 1.0 / np.sqrt(1.0 + (low_hz / np.maximum(freqs, 1.0)) ** 4)
    hp[freqs == 0] = 0.0
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(high_hz, 80.0)) ** 4)
    return np.fft.irfft(spec * hp * lp, n=len(wav)).astype(np.float32)


def apply_synth_rir(wav: np.ndarray, rt60_s: float, wet: float, rng: np.random.Generator) -> np.ndarray:
    """Apply lightweight synthetic room impulse response (RT60 typically 0.10-0.30s)."""
    if wav.size == 0 or wet <= 0.0:
        return wav.astype(np.float32)
    rt60_clamped = float(np.clip(rt60_s, 0.10, 0.30))
    rir_len = max(int(SR * rt60_clamped), 64)
    t = np.arange(rir_len, dtype=np.float32) / SR
    decay = np.exp(-6.9078 * t / rt60_clamped)
    rir = rng.standard_normal(rir_len).astype(np.float32) * decay
    rir[0] = 1.0
    rir /= max(float(np.sqrt(np.sum(rir ** 2))), 1e-6)
    n_fft = 1 << int(np.ceil(np.log2(len(wav) + rir_len)))
    wet_sig = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[: len(wav)]
    out = (1.0 - wet) * wav + wet * wet_sig.astype(np.float32)
    return out.astype(np.float32)


def fade_edges(wav: np.ndarray, fade_ms: float = 10.0) -> np.ndarray:
    """Symmetric micro-fade at waveform boundaries to avoid DC click."""
    n = min(int(SR * fade_ms / 1000.0), len(wav) // 4)
    if n <= 1:
        return wav.astype(np.float32)
    out = wav.astype(np.float32).copy()
    theta = np.linspace(0.0, np.pi, n, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(theta))
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _find_speech_onset_frame(
    rms: np.ndarray,
    thresh: float,
    max_bridge_frames: int = 3,
) -> int | None:
    """Find true speech onset frame, skipping isolated pre-speech breaths/clicks followed by silence."""
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return None
    p90 = float(np.percentile(rms, 90)) if rms.size else 0.0
    main_thresh = max(0.12 * p90, thresh)
    main_active = np.where(rms >= main_thresh)[0]
    if main_active.size == 0:
        return int(active[0])

    # Require follow-up speech energy within 50ms (5 frames) to ignore isolated transient clicks
    main_start = int(main_active[0])
    sustained_thresh = max(0.10 * p90, thresh)
    for idx in main_active:
        i = int(idx)
        window = rms[i + 1 : min(len(rms), i + 6)]
        if window.size > 0 and float(np.max(window)) >= sustained_thresh:
            main_start = i
            break

    # Walk backward from main_start while energy stays connected (gap <= max_bridge_frames)
    start_frame = main_start
    gap = 0
    for i in range(main_start - 1, -1, -1):
        if rms[i] >= thresh:
            start_frame = i
            gap = 0
        else:
            gap += 1
            if gap > max_bridge_frames:
                break
    return start_frame


def trim_tts_edges_symmetric(
    wav: np.ndarray,
    rng: np.random.Generator,
    threshold_db: float | None = None,
    margin_ms: float | None = None,
    frame_ms: float = 10.0,
) -> tuple[np.ndarray, float, float]:
    """Symmetric TTS waveform edge normalizer for BOTH ACT_SPEAK and ACT_LISTEN.

    Randomizes relative trim threshold in [-45, -30] dB and trailing/leading margin in [20, 50] ms
    so TTS padding cannot act as a class shortcut. Returns (trimmed_wav, threshold_db, margin_ms).
    """
    th_db = float(rng.uniform(-45.0, -30.0)) if threshold_db is None else float(np.clip(threshold_db, -45.0, -30.0))
    mg_ms = float(rng.uniform(20.0, 50.0)) if margin_ms is None else float(np.clip(margin_ms, 20.0, 50.0))

    if wav.size == 0:
        return wav.astype(np.float32), th_db, mg_ms

    hop = max(1, int(SR * frame_ms / 1000.0))
    rem = len(wav) % hop
    if rem != 0:
        padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant")
    else:
        padded = wav.astype(np.float64)
    n_frames = max(1, len(padded) // hop)
    frames = padded.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    ref_rms = float(np.percentile(rms, 95)) if rms.size else 0.0
    if ref_rms < 1e-6:
        return fade_edges(wav.astype(np.float32), fade_ms=8.0), th_db, mg_ms

    thresh = ref_rms * (10.0 ** (th_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return fade_edges(wav.astype(np.float32), fade_ms=8.0), th_db, mg_ms

    onset_frame = _find_speech_onset_frame(rms, thresh)
    start_frame = int(active[0]) if onset_frame is None else onset_frame
    margin_n = int(SR * mg_ms / 1000.0)
    start = max(0, start_frame * hop - margin_n)
    end = min(len(wav), int(active[-1] + 1) * hop + margin_n)
    trimmed = wav[start:end].astype(np.float32)
    micro_fade = float(rng.uniform(6.0, 12.0))
    return fade_edges(trimmed, fade_ms=micro_fade), th_db, mg_ms


def normalize_leading_edge_symmetric(
    wav: np.ndarray,
    rng: np.random.Generator,
    threshold_db: float | None = None,
    margin_ms: float | None = None,
    frame_ms: float = 10.0,
) -> tuple[np.ndarray, float, float]:
    """Unified leading-edge trim & margin normalizer applied identically before mix_training_turn."""
    th_db = float(rng.uniform(-45.0, -30.0)) if threshold_db is None else float(np.clip(threshold_db, -45.0, -30.0))
    mg_ms = float(rng.uniform(20.0, 50.0)) if margin_ms is None else float(np.clip(margin_ms, 20.0, 50.0))

    if wav.size == 0:
        return wav.astype(np.float32), th_db, mg_ms

    hop = max(1, int(SR * frame_ms / 1000.0))
    rem = len(wav) % hop
    padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant") if rem != 0 else wav.astype(np.float64)
    n_frames = max(1, len(padded) // hop)
    frames = padded.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    ref_rms = float(np.percentile(rms, 95)) if rms.size else 0.0
    if ref_rms < 1e-6:
        return wav.astype(np.float32), th_db, mg_ms

    thresh = ref_rms * (10.0 ** (th_db / 20.0))
    onset_frame = _find_speech_onset_frame(rms, thresh)
    if onset_frame is None:
        return wav.astype(np.float32), th_db, mg_ms

    margin_n = int(SR * mg_ms / 1000.0)
    start = max(0, onset_frame * hop - margin_n)
    out = wav[start:].astype(np.float32).copy()
    fade_n = min(int(SR * float(rng.uniform(6.0, 12.0)) / 1000.0), len(out) // 4)
    if fade_n > 1:
        theta = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
        out[:fade_n] *= 0.5 * (1.0 - np.cos(theta))
    return out, th_db, mg_ms


def find_low_energy_cut_index(
    wav: np.ndarray,
    target_idx: int,
    search_window_ms: float = 80.0,
    frame_ms: float = 10.0,
    min_cut_ms: float = 200.0,
) -> int:
    """Snap a mid-utterance slice target to an active-speech syllable valley, avoiding silence pauses."""
    n = len(wav)
    if n == 0:
        return 0
    min_idx = min(n, max(1, int(SR * min_cut_ms / 1000.0)))
    center = int(np.clip(target_idx, min_idx, n))
    win_n = int(SR * search_window_ms / 1000.0)
    lo = max(min_idx, center - win_n)
    hi = min(n, center + win_n)
    frame_n = max(1, int(SR * frame_ms / 1000.0))
    step = max(1, frame_n // 2)
    if hi - lo <= frame_n:
        return center

    # Reference active speech level across the utterance
    hop = frame_n
    rem = n % hop
    padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant") if rem != 0 else wav.astype(np.float64)
    frm_rms = np.sqrt(np.mean(padded.reshape(-1, hop) ** 2, axis=1))
    p90 = float(np.percentile(frm_rms, 90)) if frm_rms.size else 0.0
    if p90 < 1e-6:
        return center

    active_floor = max(0.16 * p90, 1e-5)
    prev_floor = max(0.18 * p90, 1e-5)
    prev_win_n = int(SR * 0.10)
    tail40_n = max(1, int(SR * 0.04))
    prev80_n = max(1, int(SR * 0.08))

    best_idx: int | None = None
    best_score = float("inf")
    for pos in range(lo, hi - frame_n + 1, step):
        end_idx = pos + frame_n
        seg = wav[pos:end_idx].astype(np.float64)
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < active_floor:
            continue
        prev_lo = max(0, pos - prev_win_n)
        prev_seg = wav[prev_lo:pos].astype(np.float64)
        prev_rms = float(np.sqrt(np.mean(prev_seg * prev_seg))) if prev_seg.size else 0.0
        if prev_rms < prev_floor:
            continue
        # Score natural mora-final falling slope (target tail40/prev80 ~ 0.65) and penalize rising onsets
        t40_lo = max(0, end_idx - tail40_n)
        p80_lo = max(0, t40_lo - prev80_n)
        t40_rms = float(np.sqrt(np.mean(wav[t40_lo:end_idx].astype(np.float64) ** 2)))
        p80_seg = wav[p80_lo:t40_lo].astype(np.float64)
        p80_rms = float(np.sqrt(np.mean(p80_seg * p80_seg))) if p80_seg.size else t40_rms
        ratio = t40_rms / max(p80_rms, 1e-6)
        rising_penalty = 2.5 * max(0.0, ratio - 0.95)
        score = abs(ratio - 0.65) + rising_penalty + 0.35 * (rms / p90)
        if score < best_score:
            best_score = score
            best_idx = end_idx

    if best_idx is not None:
        return int(np.clip(best_idx, min_idx, n))

    # Fallback: scan backward from center to avoid cutting right after a silence pause
    fallback_idx: int | None = None
    for pos in range(center - frame_n, min_idx - 1, -step):
        end_idx = pos + frame_n
        seg = wav[pos:end_idx].astype(np.float64)
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < active_floor:
            continue
        prev_lo = max(0, pos - prev_win_n)
        prev_seg = wav[prev_lo:pos].astype(np.float64)
        prev_rms = float(np.sqrt(np.mean(prev_seg * prev_seg))) if prev_seg.size else 0.0
        if prev_rms >= prev_floor:
            if fallback_idx is None:
                fallback_idx = end_idx
            t40_lo = max(0, end_idx - tail40_n)
            p80_lo = max(0, t40_lo - prev80_n)
            t40_rms = float(np.sqrt(np.mean(wav[t40_lo:end_idx].astype(np.float64) ** 2)))
            p80_seg = wav[p80_lo:t40_lo].astype(np.float64)
            p80_rms = float(np.sqrt(np.mean(p80_seg * p80_seg))) if p80_seg.size else t40_rms
            if (t40_rms / max(p80_rms, 1e-6)) <= 1.05:
                return int(np.clip(end_idx, min_idx, n))

    if fallback_idx is not None:
        return int(np.clip(fallback_idx, min_idx, n))

    return center


def apply_natural_tail_taper(
    wav: np.ndarray,
    rng: np.random.Generator,
    taper_ms_range: tuple[float, float] = (10.0, 20.0),
    decel_ms_range: tuple[float, float] = (65.0, 120.0),
    decel_end_gain_range: tuple[float, float] = (0.36, 0.68),
) -> np.ndarray:
    """Apply two-stage natural utterance-end deceleration + cosine release taper matching full-utterance TTS decay."""
    if wav.size == 0:
        return wav.astype(np.float32)

    out = wav.astype(np.float32).copy()

    # Stage 1: gentle raised-cosine energy deceleration over 65-120ms down to stochastic [0.36, 0.68]
    # Keeps active speech above threshold (preserving trail_sil_ms) while matching full-utterance tail decay.
    decel_ms = float(rng.uniform(decel_ms_range[0], decel_ms_range[1]))
    decel_n = min(int(SR * decel_ms / 1000.0), len(out) // 2)
    if decel_n > 1:
        g_end = float(rng.uniform(decel_end_gain_range[0], decel_end_gain_range[1]))
        theta_d = np.linspace(0.0, np.pi, decel_n, dtype=np.float32)
        decel_env = g_end + (1.0 - g_end) * 0.5 * (1.0 + np.cos(theta_d))
        out[-decel_n:] *= decel_env

    # Stage 2: short anti-click cosine fade to 0.0 over 10-20ms
    taper_ms = float(rng.uniform(taper_ms_range[0], taper_ms_range[1]))
    taper_n = min(int(SR * taper_ms / 1000.0), len(out) // 4)
    if taper_n > 1:
        theta = np.linspace(0.0, np.pi, taper_n, dtype=np.float32)
        out[-taper_n:] *= 0.5 * (1.0 + np.cos(theta))
    return out


def reprocess_sliced_segment(
    wav: np.ndarray,
    rng: np.random.Generator,
    threshold_db: float | None = None,
    margin_ms: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Mandatory post-slice edge reprocessing so mid-utterance cuts match full-utterance edges."""
    if wav.size == 0:
        th_db = -37.5 if threshold_db is None else float(threshold_db)
        mg_ms = 35.0 if margin_ms is None else float(margin_ms)
        return wav.astype(np.float32), th_db, mg_ms
    # Pad BOTH leading and trailing silence symmetrically before trim so sliced segments receive
    # the exact same randomized [20, 50]ms edge margins as full utterances.
    pad_n = int(SR * 0.08)
    zeros = np.zeros(pad_n, dtype=np.float32)
    padded = np.concatenate([zeros, wav.astype(np.float32), zeros])
    return trim_tts_edges_symmetric(padded, rng, threshold_db=threshold_db, margin_ms=margin_ms)


def measure_speech_tail_low_ms(wav: np.ndarray, frame_ms: float = 10.0) -> float:
    """Offline diagnostic helper: measure trailing low-energy duration (< 0.12 * p90) in speech wav.

    Used symmetrically on both ACT_SPEAK and ACT_LISTEN before adding trail_ms so that
    resulting measured trail_sil_ms faithfully reflects the annotated timing distribution
    rather than utterance-end decay differences.
    """
    if wav.size == 0:
        return 0.0
    hop = max(1, int(SR * frame_ms / 1000.0))
    rem = len(wav) % hop
    padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant") if rem != 0 else wav.astype(np.float64)
    n_frames = max(1, len(padded) // hop)
    frames = padded.reshape(n_frames, hop)
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    p90 = float(np.percentile(frm_rms, 90)) if frm_rms.size else 0.0
    if p90 < 1e-6:
        return 0.0
    thresh = max(0.12 * p90, 1e-5)
    active = np.where(frm_rms >= thresh)[0]
    if active.size == 0:
        return 0.0
    dur_ms = float(len(wav) / SR * 1000.0)
    return float(max(0.0, dur_ms - (int(active[-1]) + 1) * frame_ms))


def cap_trailing_low_energy_ms(
    wav: np.ndarray,
    max_tail_ms: float,
    rng: np.random.Generator,
    frame_ms: float = 10.0,
) -> np.ndarray:
    """Symmetrically cap excess trailing low-energy margin (< 0.12 * p90) without cutting active speech.

    Prevents trail_ms = max(0, target_trail_ms - tail_low_ms) from clamping to 0 and leaving
    oversized trailing silence inside user_wav.
    """
    if wav.size == 0:
        return wav.astype(np.float32)
    hop = max(1, int(SR * frame_ms / 1000.0))
    rem = len(wav) % hop
    padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant") if rem != 0 else wav.astype(np.float64)
    frm_rms = np.sqrt(np.mean(padded.reshape(-1, hop) ** 2, axis=1))
    p90 = float(np.percentile(frm_rms, 90)) if frm_rms.size else 0.0
    if p90 < 1e-6:
        return wav.astype(np.float32)
    thresh = max(0.12 * p90, 1e-5)
    active = np.where(frm_rms >= thresh)[0]
    if active.size == 0:
        return wav.astype(np.float32)
    active_end_samp = min(len(wav), (int(active[-1]) + 1) * hop)
    max_keep_samp = active_end_samp + max(0, int(SR * max(0.0, max_tail_ms) / 1000.0))
    if len(wav) <= max_keep_samp:
        return wav.astype(np.float32)
    out = wav[:max_keep_samp].astype(np.float32).copy()
    fade_n = min(int(SR * float(rng.uniform(6.0, 10.0)) / 1000.0), max(1, len(out) - active_end_samp), len(out) // 4)
    if fade_n > 1:
        theta = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
        out[-fade_n:] *= 0.5 * (1.0 + np.cos(theta))
    return out


def trim_tts_edges(wav: np.ndarray, margin_ms: float = 25.0, frame_ms: float = 20.0) -> np.ndarray:
    """Backward-compatible wrapper for pilot scripts (uses deterministic -36 dB threshold)."""
    rng = np.random.default_rng(0)
    clamped_mg = float(np.clip(margin_ms, 20.0, 50.0)) if margin_ms > 0 else 20.0
    out, _, _ = trim_tts_edges_symmetric(wav, rng, threshold_db=-36.0, margin_ms=clamped_mg, frame_ms=frame_ms)
    return out


def normalize_rms(wav: np.ndarray, target_rms: float) -> np.ndarray:
    r = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if wav.size else 0.0
    if r < 1e-7:
        return wav.astype(np.float32)
    return (wav * (target_rms / r)).astype(np.float32)


def normalize_active_rms(wav: np.ndarray, target_rms: float, frame_ms: float = 10.0) -> np.ndarray:
    """Normalize loudness using active-speech frames only so edge margins do not shift peak/RMS."""
    if wav.size == 0:
        return wav.astype(np.float32)
    hop = max(1, int(SR * frame_ms / 1000.0))
    rem = len(wav) % hop
    padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant") if rem != 0 else wav.astype(np.float64)
    n_frames = max(1, len(padded) // hop)
    frames = padded.reshape(n_frames, hop)
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    p90 = float(np.percentile(frm_rms, 90)) if frm_rms.size else 0.0
    if p90 < 1e-7:
        return normalize_rms(wav, target_rms)
    active = frm_rms >= (0.15 * p90)
    if not np.any(active):
        return normalize_rms(wav, target_rms)
    active_rms = float(np.sqrt(np.mean(frm_rms[active] ** 2)))
    if active_rms < 1e-7:
        return normalize_rms(wav, target_rms)
    return (wav * (target_rms / active_rms)).astype(np.float32)


def _mulaw_compand(wav: np.ndarray, mu: float = 255.0, bits: int = 8) -> np.ndarray:
    """Pure-NumPy μ-law companding to simulate VoIP / telephony quantization without external binaries."""
    x = np.clip(wav.astype(np.float64), -1.0, 1.0)
    encoded = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    levels = float(1 << (bits - 1))
    quantized = np.round(encoded * levels) / levels
    decoded = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
    return decoded.astype(np.float32)


def _soft_agc(
    wav: np.ndarray,
    target_rms: float = 0.08,
    max_gain: float = 3.0,
    noise_gate_rms: float | None = None,
) -> np.ndarray:
    """Lightweight blockwise soft-knee AGC with noise gate (does not amplify below noise floor)."""
    if wav.size == 0:
        return wav.astype(np.float32)
    hop = int(SR * 0.02)
    out = wav.astype(np.float32).copy()

    # Estimate noise-gate threshold adaptively if not provided
    n_blocks = max(1, (len(out) + hop - 1) // hop)
    block_rms = np.empty(n_blocks, dtype=np.float64)
    for b_idx, i in enumerate(range(0, len(out), hop)):
        seg = out[i : i + hop].astype(np.float64)
        block_rms[b_idx] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
    if noise_gate_rms is None:
        est_floor = float(np.percentile(block_rms, 5)) if block_rms.size else 0.008
        gate_thresh = float(np.clip(est_floor * 1.6, 0.006, 0.025))
    else:
        gate_thresh = float(max(noise_gate_rms, 1e-5))

    gain = 1.0
    for b_idx, i in enumerate(range(0, len(out), hop)):
        seg = out[i : i + hop]
        seg_rms = float(block_rms[b_idx])
        if seg_rms <= gate_thresh:
            # Below noise gate: relax toward unity gain, never amplify room tone
            desired = 1.0
        else:
            desired = min(max_gain, target_rms / max(seg_rms, gate_thresh))
        gain = 0.85 * gain + 0.15 * desired
        out[i : i + hop] = np.tanh(seg * gain * 1.15) / 1.15
    return out.astype(np.float32)


def apply_channel_degradation(
    wav: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply telecom/VoIP bandwidth & compression/AGC degradation (pure NumPy fallback)."""
    if wav.size == 0 or mode == "none":
        return wav.astype(np.float32)
    out = wav.astype(np.float32)
    if mode == "mild_agc":
        out = _soft_agc(out, target_rms=0.075, max_gain=1.8)
    elif mode == "webrtc_like":
        out = band_limit(out, float(rng.uniform(100.0, 180.0)), float(rng.uniform(4800.0, 6500.0)))
        out = _soft_agc(out, target_rms=0.08, max_gain=2.4)
    elif mode == "voip_mulaw":
        out = band_limit(out, float(rng.uniform(240.0, 320.0)), float(rng.uniform(3400.0, 4000.0)))
        out = _soft_agc(out, target_rms=0.09, max_gain=2.5)
        out = _mulaw_compand(out, mu=255.0, bits=8)
    return out.astype(np.float32)


def apply_playback_yield_fade(
    wav: np.ndarray,
    yield_trigger_sample: int,
    fade_ms: float = 60.0,
    simulated_latency_ms: float = 0.0,
) -> np.ndarray:
    """DEMO / PLAYBACK RENDERING ONLY: Apply 40-80ms cosine fade-out after optional physical latency.

    WARNING: NEVER call this function when generating training WAVs! Baking yield fade-out into
    training audio creates a causal-reversal shortcut where the model waits for AI audio to drop.
    """
    if wav.size == 0:
        return wav.astype(np.float32)
    clamped_fade_ms = float(np.clip(fade_ms, 40.0, 80.0))
    fade_n = max(1, int(SR * clamped_fade_ms / 1000.0))
    lat_n = max(0, int(SR * max(0.0, simulated_latency_ms) / 1000.0))
    start_fade = max(0, min(len(wav), yield_trigger_sample + lat_n))
    end_fade = min(len(wav), start_fade + fade_n)

    out = wav[:end_fade].astype(np.float32).copy()
    actual_n = end_fade - start_fade
    if actual_n > 1:
        theta = np.linspace(0.0, np.pi, actual_n, dtype=np.float32)
        cos_ramp = 0.5 * (1.0 + np.cos(theta))
        out[start_fade:end_fade] *= cos_ramp
    return out


def mix_training_turn(
    speech: np.ndarray,
    lead_ms: float,
    trail_ms: float,
    profile: AcousticProfile,
    rng: np.random.Generator,
    snr_db: float | None = None,
    rt60_ms: float | None = None,
    echo_src: np.ndarray | None = None,
    echo_snr_db: float = 10.0,
    apply_degradation: bool = True,
    is_playing: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Mix a clean-room training turn with continuous room tone (SNR 15-35dB) & light RIR (100-300ms).

    Strictly NO yield fade-out is applied to echo_src; echo runs uncut up to the decision boundary.
    """
    used_snr = float(rng.uniform(*profile.snr_db_range)) if snr_db is None else float(np.clip(snr_db, 15.0, 35.0))
    used_rt60_ms = float(rng.uniform(*profile.rt60_ms_range)) if rt60_ms is None else float(np.clip(rt60_ms, 100.0, 300.0))
    used_rt60_s = used_rt60_ms / 1000.0

    lead_n = max(0, int(SR * lead_ms / 1000.0))
    trail_n = max(0, int(SR * trail_ms / 1000.0))
    total_n = max(int(SR * 0.2), lead_n + len(speech) + trail_n)
    target_speech_rms = 0.068

    bed = generate_room_tone_bed(total_n, target_speech_rms, used_snr, profile, rng)
    out = bed.copy()

    if speech.size > 0:
        sp = band_limit(speech, profile.hp_hz, profile.lp_hz)
        sp = normalize_active_rms(sp, target_speech_rms)
        if is_playing:
            # Symmetric soft-knee crest limiter + +/-1.5 dB gain jitter for EVT_PLAYING turns
            # (applied identically to ACT_YIELD and ACT_CONTINUE to remove plosive vs sonorant crest shortcuts)
            knee = 0.14
            ceil = 0.22
            abs_sp = np.abs(sp)
            over = abs_sp > knee
            if np.any(over):
                headroom = ceil - knee
                sp = np.where(
                    over,
                    np.sign(sp) * (knee + headroom * np.tanh((abs_sp - knee) / headroom)),
                    sp,
                ).astype(np.float32)
            jitter_db = float(rng.uniform(-1.5, 1.5))
            sp = (sp * float(10.0 ** (jitter_db / 20.0))).astype(np.float32)
        end_sp = min(total_n, lead_n + len(sp))
        out[lead_n:end_sp] += sp[: end_sp - lead_n]

    if echo_src is not None and echo_src.size > 0:
        delay_ms = float(rng.uniform(15.0, 55.0))
        delay_n = int(SR * delay_ms / 1000.0)
        ec = band_limit(echo_src, 240.0, 4600.0)
        ec = apply_synth_rir(ec, max(used_rt60_s, 0.16), min(profile.wet + 0.08, 0.32), rng)
        target_ec_rms = target_speech_rms / (10.0 ** (echo_snr_db / 20.0))
        ec = normalize_rms(ec, target_ec_rms)
        avail = max(0, total_n - delay_n)
        if avail > 0 and len(ec) > 0:
            # Overlay echo from a random mid-utterance offset (20-75%), never always from index 0
            start_ec = int(len(ec) * float(rng.uniform(0.20, 0.75)))
            ec_seg = ec[start_ec:]
            if len(ec_seg) < avail and start_ec > 0:
                ec_seg = np.concatenate([ec_seg, ec[:start_ec]])
            n_copy = min(avail, len(ec_seg))
            ec_piece = ec_seg[:n_copy].astype(np.float32).copy()
            # Micro anti-click fade-in ONLY at start of mid-offset echo (NO fade-out at end!)
            fade_in_n = min(int(SR * 0.006), len(ec_piece) // 4)
            if fade_in_n > 1:
                theta = np.linspace(0.0, np.pi, fade_in_n, dtype=np.float32)
                ec_piece[:fade_in_n] *= 0.5 * (1.0 - np.cos(theta))
            out[delay_n : delay_n + n_copy] += ec_piece

    # Mandatory post-concatenation light RIR (RT60 100-300ms) to mask TTS & splice boundaries
    out = apply_synth_rir(out, used_rt60_s, profile.wet, rng)
    if apply_degradation:
        out = apply_channel_degradation(out, profile.degradation, rng)

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if is_playing and peak > 1e-6:
        # Class-independent peak target for EVT_PLAYING (identical for ACT_YIELD / ACT_CONTINUE)
        out = out * (float(rng.uniform(0.17, 0.32)) / peak)
    elif peak > 0.92:
        out = out * (0.92 / peak)

    meta = {
        "snr_db": round(used_snr, 2),
        "rt60_ms": round(used_rt60_ms, 1),
    }
    return out.astype(np.float32), meta


def mix_on_noise_bed(
    speech: np.ndarray,
    lead_ms: float,
    trail_ms: float,
    profile: AcousticProfile,
    rng: np.random.Generator,
    echo_src: np.ndarray | None = None,
    echo_snr_db: float = 10.0,
) -> np.ndarray:
    """Backward-compatible wrapper around mix_training_turn."""
    out, _ = mix_training_turn(
        speech=speech,
        lead_ms=lead_ms,
        trail_ms=trail_ms,
        profile=profile,
        rng=rng,
        echo_src=echo_src,
        echo_snr_db=echo_snr_db,
        apply_degradation=False,
    )
    return out


def measure_wav_stats(wav: np.ndarray) -> dict[str, float]:
    """Offline diagnostic statistics for dataset auditing (NOT a runtime VAD)."""
    if wav.size == 0:
        return {
            "duration_s": 0.0,
            "rms": 0.0,
            "peak": 0.0,
            "lead_sil_ms": 0.0,
            "trail_sil_ms": 0.0,
            "active_ratio": 0.0,
            "tail_energy_decay_ratio": 1.0,
            "digital_zero_frames": 0,
            "digital_zero_ratio": 0.0,
        }
    hop = int(SR * 0.01)  # 10ms frames
    rem = len(wav) % hop
    padded = np.pad(wav.astype(np.float64), (0, hop - rem), mode="constant") if rem != 0 else wav.astype(np.float64)
    n_frames = max(1, len(padded) // hop)
    frames = padded.reshape(n_frames, hop)
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # Noise-floor-adaptive silence threshold (5th percentile stays inside lead/trail room tone even on 3-5s clips)
    noise_floor = float(np.percentile(frm_rms, 5)) if frm_rms.size else 0.0
    p90 = float(np.percentile(frm_rms, 90)) if frm_rms.size else 0.0
    speech_thresh = max(
        noise_floor * 2.5,
        noise_floor + 0.12 * max(p90 - noise_floor, 0.0),
        0.006,
    )
    active = np.where(frm_rms >= speech_thresh)[0]
    dur_ms = float(len(wav) / SR * 1000.0)
    lead_sil_ms = float(active[0] * 10.0) if active.size else dur_ms
    trail_sil_ms = float(max(0.0, dur_ms - (int(active[-1]) + 1) * 10.0)) if active.size else dur_ms
    active_ratio = float(len(active) / n_frames) if n_frames else 0.0

    # Trailing energy decay ratio (final 40ms of active speech vs preceding 80ms)
    if active.size:
        end_samp = min(len(wav), (int(active[-1]) + 1) * hop)
        tail_40 = wav[max(0, end_samp - int(SR * 0.04)) : end_samp].astype(np.float64)
        prev_80 = wav[max(0, end_samp - int(SR * 0.12)) : max(0, end_samp - int(SR * 0.04))].astype(np.float64)
        tail_rms = float(np.sqrt(np.mean(tail_40 ** 2))) if tail_40.size else 0.0
        prev_rms = float(np.sqrt(np.mean(prev_80 ** 2))) if prev_80.size else tail_rms
        tail_decay_ratio = float(np.clip(tail_rms / max(prev_rms, 1e-6), 0.0, 5.0))
    else:
        tail_decay_ratio = 1.0

    # Strict contiguous >10ms run-length digital-zero detection
    is_zero = np.abs(wav) < 1e-6
    min_run_samples = hop  # strictly > 10ms (> 160 samples at 16kHz)
    zero_samples_in_long_runs = 0
    if np.any(is_zero):
        padded_z = np.concatenate(([False], is_zero, [False]))
        diffs = np.diff(padded_z.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        run_lengths = ends - starts
        long_runs = run_lengths[run_lengths > min_run_samples]
        zero_samples_in_long_runs = int(np.sum(long_runs))
    zero_frames = int(zero_samples_in_long_runs // hop)
    zero_ratio = float(zero_samples_in_long_runs / max(len(wav), 1))

    return {
        "duration_s": round(len(wav) / SR, 3),
        "rms": round(float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))), 5),
        "peak": round(float(np.max(np.abs(wav))), 4),
        "lead_sil_ms": round(lead_sil_ms, 1),
        "trail_sil_ms": round(trail_sil_ms, 1),
        "active_ratio": round(active_ratio, 3),
        "tail_energy_decay_ratio": round(tail_decay_ratio, 4),
        "digital_zero_frames": zero_frames,
        "digital_zero_ratio": round(zero_ratio, 6),
    }


def save_pcm16_wav(path: Path, wav: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def load_pcm16_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    pcm = np.frombuffer(raw, dtype=np.int16)
    return (pcm.astype(np.float32) / 32767.0).astype(np.float32)
