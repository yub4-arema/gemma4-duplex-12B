"""Create real-mic acoustically augmented Duplex sessions for v0.5 training and evaluation.

Applies realistic room/microphone degradation (highpass/lowpass coloration, early-reflection
room reverb, low-level pink/ambient noise, gain variation, and leading/trailing silence jitter)
strictly to train-only sessions (zero val leakage) plus a separate mic-augmented val set.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random
import wave

import numpy as np

from tofu_llm.schema import StreamSession

SR = 16000


def _read_wav_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _write_wav_f32(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(x, -0.99, 0.99)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _one_pole_hp(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / SR
    alpha = rc / (rc + dt)
    # Vectorized FFT bandpass is faster and cleaner in pure numpy
    freqs = np.fft.rfftfreq(len(x), d=dt)
    spec = np.fft.rfft(x)
    hp = freqs / np.sqrt(freqs * freqs + cutoff_hz * cutoff_hz)
    return np.fft.irfft(spec * hp, n=len(x)).astype(np.float32)


def _mic_bandpass(x: np.ndarray, hp_hz: float, lp_hz: float) -> np.ndarray:
    n = len(x)
    if n < 32:
        return x
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec = np.fft.rfft(x)
    hp = (freqs * freqs) / (freqs * freqs + hp_hz * hp_hz + 1e-12)
    lp = (lp_hz * lp_hz) / (freqs * freqs + lp_hz * lp_hz + 1e-12)
    return np.fft.irfft(spec * hp * lp, n=n).astype(np.float32)


def _synth_room_reverb(x: np.ndarray, rng: np.random.Generator, rt60_s: float, wet: float) -> np.ndarray:
    ir_len = min(int(SR * rt60_s), int(SR * 0.4))
    if ir_len < 64 or len(x) < 64:
        return x
    t = np.arange(ir_len, dtype=np.float32) / SR
    decay = np.exp(-6.9078 * t / max(0.08, rt60_s))
    ir = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.18
    ir[0] = 1.0
    # Add 3 discrete early reflections (8ms - 45ms)
    for d_ms, amp in [(rng.uniform(8, 18), 0.28), (rng.uniform(19, 32), 0.18), (rng.uniform(33, 50), 0.11)]:
        idx = int(SR * d_ms / 1000.0)
        if idx < ir_len:
            ir[idx] += amp * (1.0 if rng.random() > 0.5 else -1.0)
    ir = ir / (np.sqrt(np.sum(ir * ir)) + 1e-8)
    # Fast FFT convolution
    n_fft = 1 << (len(x) + ir_len - 1).bit_length()
    y_wet = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(ir, n=n_fft), n=n_fft)[: len(x)]
    return ((1.0 - wet) * x + wet * y_wet).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 40.0))
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n).astype(np.float32)
    rms = np.sqrt(np.mean(pink * pink) + 1e-12)
    return pink / rms


def augment_waveform(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # 1. Leading / trailing silence jitter (50ms - 220ms)
    lead = int(SR * rng.uniform(0.05, 0.22))
    trail = int(SR * rng.uniform(0.05, 0.22))
    y = np.concatenate([np.zeros(lead, dtype=np.float32), x, np.zeros(trail, dtype=np.float32)])

    # 2. Mic bandpass coloration
    y = _mic_bandpass(y, hp_hz=float(rng.uniform(85.0, 155.0)), lp_hz=float(rng.uniform(5200.0, 7200.0)))

    # 3. Synthetic room reverb
    y = _synth_room_reverb(y, rng, rt60_s=float(rng.uniform(0.14, 0.34)), wet=float(rng.uniform(0.12, 0.28)))

    # 4. Ambient pink/room noise at SNR 16..28 dB
    sig_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if sig_rms > 1e-4:
        snr_db = float(rng.uniform(16.0, 28.0))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        y = y + _pink_noise(len(y), rng) * noise_rms

    # 5. Realistic mic gain variation
    gain = float(rng.uniform(0.45, 1.15))
    y = y * gain
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.96:
        y = y * (0.96 / peak)
    return y


def process_sessions(
    sessions: list[StreamSession],
    audio_root: Path,
    out_audio_dir: Path,
    out_jsonl: Path,
    suffix: str,
    seed: int,
) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    out_lines: list[str] = []
    wav_cnt = 0
    for s in sessions:
        new_turns = []
        for idx, t in enumerate(s.turns):
            ev = t.event
            if ev.voice is not None and ev.voice.audio_path:
                src_path = audio_root / ev.voice.audio_path
                if src_path.exists():
                    x = _read_wav_f32(src_path)
                    y = augment_waveform(x, rng)
                    rel_out = out_audio_dir / f"{s.session_id}{suffix}_t{idx:02d}.wav"
                    _write_wav_f32(audio_root / rel_out, y)
                    wav_cnt += 1
                    ev = ev.model_copy(
                        update={
                            "voice": ev.voice.model_copy(
                                update={"audio_path": rel_out.as_posix()}
                            )
                        }
                    )
            new_turns.append(t.model_copy(update={"event": ev}))
        aug_s = s.model_copy(
            update={
                "session_id": f"{s.session_id}{suffix}",
                "turns": new_turns,
            }
        )
        out_lines.append(aug_s.model_dump_json())

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(out_lines), wav_cnt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-in", type=Path, default=Path("data/processed/train_v04.jsonl"))
    ap.add_argument("--val-in", type=Path, default=Path("data/processed/val_v04.jsonl"))
    ap.add_argument("--audio-root", type=Path, default=Path("."))
    ap.add_argument("--train-count", type=int, default=180)
    ap.add_argument("--seed", type=int, default=202605)
    args = ap.parse_args()

    py_rng = random.Random(args.seed)

    # Load ONLY StreamSession records from train_v04.jsonl (skip ReplaySession)
    train_by_cat: dict[str, list[StreamSession]] = defaultdict(list)
    for raw in args.train_in.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            s = StreamSession.model_validate_json(raw)
        except Exception:
            continue
        if any(t.event.voice and t.event.voice.audio_path for t in s.turns):
            train_by_cat[s.scenario_category].append(s)

    # Stratified sample up to args.train_count
    selected_train: list[StreamSession] = []
    cats = sorted(train_by_cat.keys())
    per_cat = max(1, args.train_count // max(1, len(cats)))
    leftovers: list[StreamSession] = []
    for c in cats:
        items = list(train_by_cat[c])
        py_rng.shuffle(items)
        selected_train.extend(items[:per_cat])
        leftovers.extend(items[per_cat:])
    py_rng.shuffle(leftovers)
    while len(selected_train) < args.train_count and leftovers:
        selected_train.append(leftovers.pop())

    n_tr, w_tr = process_sessions(
        selected_train,
        audio_root=args.audio_root,
        out_audio_dir=Path("data/audio_v05_micaug/train"),
        out_jsonl=Path("data/raw/v05_micaug_train.jsonl"),
        suffix="_micaug",
        seed=args.seed,
    )
    print(f"Train mic-aug: {n_tr} sessions, {w_tr} WAVs -> data/raw/v05_micaug_train.jsonl")

    val_sessions: list[StreamSession] = []
    for raw in args.val_in.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            val_sessions.append(StreamSession.model_validate_json(raw))
        except Exception:
            continue

    n_va, w_va = process_sessions(
        val_sessions,
        audio_root=args.audio_root,
        out_audio_dir=Path("data/audio_v05_micaug/val"),
        out_jsonl=Path("data/processed/val_v05_micaug.jsonl"),
        suffix="_micaug",
        seed=args.seed + 1,
    )
    print(f"Val mic-aug:   {n_va} sessions, {w_va} WAVs -> data/processed/val_v05_micaug.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
