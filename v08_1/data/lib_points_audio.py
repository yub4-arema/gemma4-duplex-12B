"""判定点の音（PHASE2 #4・#7）: 末尾無音を D どおりに付け、全判定に同じ加工をかける。

部品（ピンクノイズ・帯域制限・残響・無音の測り方）は v08/scripts/lib_acoustics.py から借りる。
v08 の trim_tts_edges / cap_trailing_low_energy_ms は使わない（末尾を上限で切って D を壊すため）。

ルール（PLAN §4.2・§4.4）:
- 末尾無音は pause_ms をデジタルゼロではなく部屋の音で埋める
- 加工（部屋の音 SNR 15〜35 dB・残響 RT60 100〜300 ms・帯域制限）はラベルで変えない
- 完全な無音（デジタルゼロ）を残さない
"""
from __future__ import annotations

import pathlib, sys
import numpy as np

V08 = pathlib.Path(__file__).resolve().parents[2] / "v08" / "scripts"
sys.path.insert(0, str(V08))
import lib_acoustics as la  # noqa: E402

SR = la.SR  # 16 kHz
TARGET_RMS = 0.1  # 発話の RMS（約 −20 dBFS）。全判定で同じ（私の決め）


def speech_span(wav: np.ndarray, frame_ms: float = 10.0, rel_db: float = -35.0):
    """発話の始まりと終わり（サンプル）。p95 のフレーム RMS から rel_db 下を発話とみなす。"""
    hop = int(SR * frame_ms / 1000)
    n = len(wav) // hop
    if n == 0:
        return 0, len(wav)
    fr = np.sqrt(np.mean(wav[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = np.percentile(fr, 95)
    if ref < 1e-6:
        return 0, 0
    act = np.where(fr >= ref * 10 ** (rel_db / 20))[0]
    if act.size == 0:
        return 0, 0
    return int(act[0] * hop), int((act[-1] + 1) * hop)


def trim_to_speech(wav: np.ndarray, margin_ms: float = 20.0) -> np.ndarray:
    """発話の前後を、余白 margin_ms だけ残して切る（末尾の無音は後で D から付け直す）。"""
    s, e = speech_span(wav)
    m = int(SR * margin_ms / 1000)
    return wav[max(0, s - m): min(len(wav), e + m)].astype(np.float32)


def cut_at_time(wav: np.ndarray, t_sec: float, pause_ms: float) -> np.ndarray:
    """時刻 t_sec で切り、末尾に pause_ms の無音（あとで部屋の音になる）をつける。
    強制アラインメントで決めた t_sec を使う（PHASE2 #10 の検査 1 が前提）。"""
    cut = wav[: int(round(t_sec * SR))]
    return np.concatenate([cut, np.zeros(int(round(SR * pause_ms / 1000)), dtype=np.float32)])


def pick_profile(rng: np.random.Generator) -> dict:
    """加工の条件を 1 点ごとに引く。引く分布はラベルに依存しない（判定で条件が変わらない）。"""
    return dict(
        snr_db=float(rng.uniform(15.0, 35.0)),
        rt60_s=float(rng.uniform(0.10, 0.30)),
        wet=float(rng.uniform(0.08, 0.22)),
        lp_hz=float(rng.uniform(5200.0, 7000.0)),
        hp_hz=float(rng.uniform(95.0, 150.0)),
    )


def process_point(wav: np.ndarray, rng: np.random.Generator, cond: dict | None = None) -> tuple[np.ndarray, dict]:
    """判定点の音に加工をかける。
    末尾の無音は既に 0 のまま入っているので、加工の後に部屋の音（SNR 指定）で置き換える。
    デジタルゼロは残さない（全区間に部屋の音を重ねる）。"""
    cond = cond or pick_profile(rng)
    x = wav.astype(np.float32)
    peak_rms = float(np.sqrt(np.mean(x[x != 0] ** 2))) if np.any(x != 0) else 1e-3
    x = la.band_limit(x, cond["hp_hz"], cond["lp_hz"])
    x = la.apply_synth_rir(x, cond["rt60_s"], cond["wet"], rng)
    # 部屋の音: 発話の RMS 基準で SNR を決め、全区間に重ねる（無音の区間も含めて 0 にしない）
    bed = la.generate_room_tone_bed(len(x), peak_rms, cond["snr_db"], la.AcousticProfile(
        "pt", cond["hp_hz"], cond["lp_hz"], cond["rt60_s"], cond["wet"], 0.0), rng)
    x = x + bed.astype(np.float32)
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    return x, cond


def finish_point(speech: np.ndarray, pause_ms: float, rng: np.random.Generator, cond: dict | None = None):
    """発話（末尾は切ってある）に加工をかけ、測った末尾無音が pause_ms になるように無音を足す。
    残響の尾は無音の一部になるので、先に残響後の末尾を測り、足りない分だけ無音を付ける。
    返り値: (音, 条件)。音は 16 kHz float、部屋の音で全区間を埋める（デジタルゼロなし）。"""
    cond = cond or pick_profile(rng)
    x = speech.astype(np.float32)
    # 発話の音量をすべての判定で同じ RMS にそろえる（私の決め。2026-12-12）。
    # 揃えないと、切った発話の音量の違いが末尾の部屋の音の大きさに出て、判定の手がかりになるため（検査 2）
    nz = x[x != 0]
    if nz.size:
        x = x * (TARGET_RMS / max(float(np.sqrt(np.mean(nz.astype(np.float64) ** 2))), 1e-6))
        x = np.clip(x, -1.0, 1.0).astype(np.float32)
    peak_rms = float(np.sqrt(np.mean(x[x != 0] ** 2))) if np.any(x != 0) else 1e-3
    x = la.band_limit(x, cond["hp_hz"], cond["lp_hz"])
    x = la.apply_synth_rir(x, cond["rt60_s"], cond["wet"], rng)
    tau = trailing_silence_ms(x)
    pad = int(round(SR * max(0.0, pause_ms - tau) / 1000))
    x = np.concatenate([x, np.zeros(pad, dtype=np.float32)])
    bed = la.generate_room_tone_bed(len(x), peak_rms, cond["snr_db"], la.AcousticProfile(
        "pt", cond["hp_hz"], cond["lp_hz"], cond["rt60_s"], cond["wet"], 0.0), rng)
    y = np.clip(x + bed.astype(np.float32), -1.0, 1.0).astype(np.float32)
    return y, cond


def save_point_wav(path, wav: np.ndarray, rng=None) -> None:
    """32 bit float の WAV で保存（16 kHz）。16 bit に丸めると、ノイズ床の低い所で
    偶然 0 になるサンプルが 0.1〜0.2% 出て、デジタル無音と区別できなくなるため。rng は互換のため残す。"""
    import soundfile as sf
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wav, -1.0, 1.0).astype(np.float32), SR, subtype="FLOAT")


def digital_zero_ratio(wav: np.ndarray) -> float:
    return float(np.mean(wav == 0.0)) if wav.size else 1.0


def trailing_silence_ms(wav: np.ndarray, frame_ms: float = 10.0, rel_db: float = -10.0) -> float:
    """末尾無音（検査用）。発話の p95 のフレーム RMS から rel_db 下より小さい区間を、末尾から数える。
    v08 の measure_speech_tail_low_ms は 0.12×p90（約 -18 dB）を使うが、部屋の音が SNR 15 dB の
    ときに発話扱いされてしまうので、ここでは -10 dB に締める。"""
    hop = int(SR * frame_ms / 1000)
    n = len(wav) // hop
    if n == 0:
        return 0.0
    fr = np.sqrt(np.mean(wav[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = np.percentile(fr, 95)
    if ref < 1e-6:
        return float(n * frame_ms)
    low = fr < ref * 10 ** (rel_db / 20)
    k = 0
    for v in low[::-1]:
        if not v:
            break
        k += 1
    return float(k * frame_ms)


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """FFT で 16 kHz にする（sr が 16 kHz の倍数でも、そうでなくても使える）。"""
    if sr == SR:
        return x.astype(np.float32)
    n_out = int(round(len(x) * SR / sr))
    spec = np.fft.rfft(x.astype(np.float64))
    m_out = n_out // 2 + 1
    spec_out = np.zeros(m_out, dtype=complex)
    k = min(len(spec), m_out)
    spec_out[:k] = spec[:k]
    return (np.fft.irfft(spec_out, n=n_out) * (n_out / len(x))).astype(np.float32)


def read_wav_16k(path) -> np.ndarray:
    """WAV（16 bit PCM も 32 bit float も可、モノラル化）を読んで 16 kHz の float にする。"""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return resample_to_16k(x, sr)


def trim_end_strict(x: np.ndarray, frame_ms: float = 10.0, rel_db: float = -35.0) -> np.ndarray:
    """全判定で同じ末尾の規則（2026-12-12 夜（5）。Opus レビュー 3-1）。
    p95 のフレーム RMS から −35 dB より小さい末尾のフレームを落とす（部屋の音を足す前のきれいな音で決める）。"""
    hop = int(SR * frame_ms / 1000)
    n = len(x) // hop
    if n < 2:
        return x
    fr = np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = np.percentile(fr, 95)
    if ref < 1e-6:
        return x
    loud = np.where(fr >= ref * 10 ** (rel_db / 20))[0]
    if len(loud) == 0:
        return x
    end = (loud[-1] + 1) * hop
    return x[:end].copy()
