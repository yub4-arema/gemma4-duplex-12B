"""audio_dsp.py: 音声の整形部品。判断には使わない（session / server が呼ばないことは別に検査する）。"""
from __future__ import annotations

import numpy as np
import pytest

from tofu_duplex import audio_dsp as D


def sine(n=16000, amp=0.3):
    return (amp * np.sin(2 * np.pi * 220 * np.arange(n) / 16000)).astype(np.float32)


def test_resample_to_16k_length_and_dtype():
    x = sine(48000)
    y = D.resample_to_16k(x, 48000)
    assert abs(len(y) - 16000) <= 1 and y.dtype == np.float32
    assert np.array_equal(D.resample_to_16k(sine(), 16000), sine())


def test_wav_roundtrip(tmp_path):
    x = sine()
    D.save_wav_f32(tmp_path / "a.wav", x)
    assert np.allclose(D.read_wav_16k(tmp_path / "a.wav"), x, atol=1e-6)
    D.save_wav_pcm16(tmp_path / "b.wav", x)
    assert np.allclose(D.read_wav_16k(tmp_path / "b.wav"), x, atol=1e-3)


def test_digital_zero_ratio_and_active_rms():
    assert D.digital_zero_ratio(np.zeros(10, dtype=np.float32)) == 1.0
    assert D.digital_zero_ratio(np.array([], dtype=np.float32)) == 1.0
    assert D.digital_zero_ratio(np.array([0, 1.0], dtype=np.float32)) == 0.5
    assert D.active_rms(np.zeros(8)) == 0.0
    assert D.active_rms(np.array([0.0, 0.5, -0.5])) == pytest.approx(0.5)


def test_normalize_rms():
    y = D.normalize_rms(sine(), D.TARGET_RMS)
    assert float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) == pytest.approx(D.TARGET_RMS, rel=1e-3)
    z = np.zeros(10, dtype=np.float32)
    assert np.array_equal(D.normalize_rms(z, 0.1), z)


def test_comfort_floor_removes_exact_zeros_and_is_deterministic():
    z = np.zeros(16000, dtype=np.float32)
    a = D.ensure_comfort_floor(z)
    b = D.ensure_comfort_floor(z)
    assert not np.any(a == 0.0) and np.array_equal(a, b)
    rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    assert rms == pytest.approx(D.COMFORT_FLOOR_RMS, rel=0.2)
    assert D.ensure_comfort_floor(np.zeros(0, dtype=np.float32)).size == 0
    assert float(np.max(np.abs(D.ensure_comfort_floor(sine(amp=1.0)))) ) <= 1.0


def test_noise_generators_have_requested_length():
    rng = np.random.default_rng(0)
    assert len(D.pink_noise(1000, rng)) == 1000 and len(D.brown_noise(1000, rng)) == 1000
    assert len(D.band_limit(D.pink_noise(4000, rng), 80, 4800)) == 4000


def test_micro_fade_tail_only_touches_the_tail():
    x = np.ones(1600, dtype=np.float32)
    y = D.micro_fade_tail(x)
    assert np.array_equal(y[:1000], x[:1000]) and y[-1] < 1.0 and x[-1] == 1.0


def test_find_speech_bounds_and_trim():
    x = np.concatenate([np.zeros(8000), sine(8000), np.zeros(8000)]).astype(np.float32)
    s, e = D.find_speech_bounds(x)
    assert 7000 <= s <= 8100 and 15900 <= e <= 17000
    assert D.find_speech_bounds(np.zeros(1000, dtype=np.float32)) == (0, 0)
    t = D.trim_to_speech(x)
    assert 8000 <= len(t) < len(x)
    assert len(D.trim_to_speech(np.zeros(100, dtype=np.float32))) == 100
