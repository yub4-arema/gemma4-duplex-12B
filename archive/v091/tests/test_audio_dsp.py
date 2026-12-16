from __future__ import annotations

import pathlib
import sys

import numpy as np

V09_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex import audio_dsp as dsp  # noqa: E402


def _synthetic_speech(duration_s: float = 1.2, freq_hz: float = 220.0) -> np.ndarray:
    n = int(duration_s * dsp.SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / dsp.SAMPLE_RATE
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t)
    sig = 0.1 * env * (
        0.7 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * (freq_hz * 2.1) * t)
    )
    return sig.astype(np.float32)


def test_clean_room_has_no_legacy_imports() -> None:
    text = (V09_SRC / "tofu_duplex" / "audio_dsp.py").read_text(encoding="utf-8")
    for forbidden in ("tofu_llm", "v08_1", "v08"):
        assert forbidden not in text


def test_resample_48k_to_16k_preserves_duration_and_tone() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    wav48 = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav16 = dsp.resample_to_16k(wav48, sr)
    assert wav16.dtype == np.float32
    assert wav16.size == 16000
    assert abs(dsp.active_rms(wav16) - dsp.active_rms(wav48)) < 0.01


def test_zero_digital_zeros_across_normal_hard_gate_and_idle() -> None:
    rng = np.random.default_rng(42)
    speech = _synthetic_speech(1.0)
    for hard_gate in (False, True):
        y, meta = dsp.render_point_audio(speech, lead_in_ms=320.0, pause_ms=400.0, rng=rng, hard_gate=hard_gate)
        assert dsp.digital_zero_ratio(y) == 0.0
        assert meta["digital_zero_ratio"] == 0.0

        y_mid, _ = dsp.render_point_audio(speech, lead_in_ms=250.0, pause_ms=0.0, rng=rng, hard_gate=hard_gate)
        assert dsp.digital_zero_ratio(y_mid) == 0.0

        y_idle, _ = dsp.render_idle_audio(2.0, rng=rng, hard_gate=hard_gate, transient_click=True)
        assert dsp.digital_zero_ratio(y_idle) == 0.0


def test_pause_timing_accuracy_and_zero_pause_mid_cut() -> None:
    rng = np.random.default_rng(123)
    speech = _synthetic_speech(0.9)

    for target_pause in (220.0, 520.0, 850.0):
        y, meta = dsp.render_point_audio(speech, lead_in_ms=350.0, pause_ms=target_pause, rng=rng)
        assert abs(meta["measured_pause_ms"] - target_pause) <= 30.0
        assert y.size > int((0.35 + 0.9 + target_pause / 1000.0) * dsp.SAMPLE_RATE) - 800

    y_zero, meta_zero = dsp.render_point_audio(speech, lead_in_ms=300.0, pause_ms=0.0, rng=rng)
    assert meta_zero["measured_pause_ms"] <= 20.0
    assert abs(y_zero.size - int((0.30 + 0.9) * dsp.SAMPLE_RATE)) <= 40


def test_ai_bleed_level_matches_faint_headset_leak() -> None:
    rng = np.random.default_rng(9)
    ai = _synthetic_speech(2.0, freq_hz=330.0)
    y_idle, meta = dsp.render_idle_audio(
        1.5,
        rng=rng,
        hard_gate=True,
        ai_bleed_16k=ai,
        bleed_db=-28.0,
        bleed_delay_ms=30.0,
    )
    assert meta["ai_bleed_db"] == -28.0
    expected_rms = dsp.TARGET_RMS * (10.0 ** (-28.0 / 20.0))
    # Measured active RMS after delay should sit close to expected bleed + comfort floor
    measured = dsp.active_rms(y_idle[int(0.05 * dsp.SAMPLE_RATE) :])
    assert 0.5 * expected_rms <= measured <= 1.8 * expected_rms


def test_soft_japanese_ending_is_never_chopped() -> None:
    rng = np.random.default_rng(77)
    n_main = int(1.4 * dsp.SAMPLE_RATE)
    n_soft = int(0.6 * dsp.SAMPLE_RATE)
    t_main = np.arange(n_main, dtype=np.float32) / dsp.SAMPLE_RATE
    t_soft = np.arange(n_soft, dtype=np.float32) / dsp.SAMPLE_RATE
    main = 0.2 * np.sin(2.0 * np.pi * 240.0 * t_main)
    # Quiet ending -18 dB below main body (amplitude factor ~0.125)
    soft = (0.2 * (10.0 ** (-18.0 / 20.0))) * np.sin(2.0 * np.pi * 200.0 * t_soft)
    speech = np.concatenate([main, soft]).astype(np.float32)

    y, meta = dsp.render_point_audio(speech, lead_in_ms=300.0, pause_ms=400.0, rng=rng)
    assert abs(meta["total_ms"] - (300.0 + 2000.0 + 400.0)) <= 5.0
    assert dsp.active_rms(y[int(1.8 * dsp.SAMPLE_RATE) : int(2.2 * dsp.SAMPLE_RATE)]) > 0.005


def test_skip_degradation_preserves_length_and_zero_free() -> None:
    rng = np.random.default_rng(88)
    speech = _synthetic_speech(1.1)
    y, meta = dsp.render_point_audio(
        speech, lead_in_ms=250.0, pause_ms=350.0, rng=rng, skip_degradation=True
    )
    assert meta["skip_degradation"] is True
    assert dsp.digital_zero_ratio(y) == 0.0
    assert abs(meta["total_ms"] - (250.0 + 1100.0 + 350.0)) <= 5.0


def test_preexisting_quiet_pause_does_not_stack_and_snr_in_bounds() -> None:
    rng = np.random.default_rng(99)
    prof = dsp.pick_acoustic_profile(rng)
    assert 20.0 <= prof.snr_db <= 38.0
    speech = np.concatenate(
        [_synthetic_speech(0.8), np.zeros(int(0.25 * dsp.SAMPLE_RATE), dtype=np.float32)]
    )
    y, meta = dsp.render_point_audio(speech, lead_in_ms=300.0, pause_ms=400.0, rng=rng, profile=prof)
    # 250ms pre-existing dead silence inside `speech` should be subtracted from the 400ms added pause.
    assert meta["added_pause_ms"] <= 200.0
    assert abs(meta["measured_pause_ms"] - 400.0) <= 60.0
    assert y.size < int((0.30 + 0.80 + 0.65) * dsp.SAMPLE_RATE)
