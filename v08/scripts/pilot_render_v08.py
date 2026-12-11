"""Generate 5 representative v0.8 pilot WAV samples using Irodori-TTS v5 + lib_acoustics.

Run inside Irodori-TTS uv environment:
  uv run --no-sync --project C:\\Users\\tsuch\\dev\\tofu\\Irodori-TTS python ^
    C:\\Users\\tsuch\\dev\\tofu\\tofu-llm\\v08\\scripts\\pilot_render_v08.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import resample_poly

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_REPO_ROOT = _V08_ROOT.parent
_IRODORI_ROOT = _REPO_ROOT.parent / "Irodori-TTS"
for _p in (_SCRIPT_DIR, _IRODORI_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, download_hf_checkpoint
from lib_acoustics import PROFILES, SR, fade_edges, measure_wav_stats, mix_on_noise_bed, save_pcm16_wav, trim_tts_edges

OUT_DIR = _V08_ROOT / "outputs" / "pilot_audio"
TOFU_SPEAKER = _REPO_ROOT.parent / "voice" / "tofu-v5.speaker.safetensors"


def synth_16k(rt: InferenceRuntime, text: str, caption: str | None, style: str, ref_embed: Path | None = None) -> np.ndarray:
    req = SamplingRequest(
        text=text,
        voice_caption=caption if ref_embed is None else None,
        style_caption=style,
        ref_embed=str(ref_embed) if ref_embed is not None else None,
        num_steps=12,
    )
    res = rt.synthesize(req)
    wav = res.audio.detach().float().cpu().numpy()
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    src_sr = int(res.sample_rate)
    if src_sr != SR:
        from math import gcd
        g = gcd(src_sr, SR)
        wav = resample_poly(wav, SR // g, src_sr // g).astype(np.float32)
    return trim_tts_edges(wav, margin_ms=15.0)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261210)
    ckpt = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only")
    t0 = time.perf_counter()
    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=ckpt, model_device="cuda", model_precision="bf16", codec_device="cuda", codec_precision="bf16")
    )
    print(f"Irodori-TTS loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    manifest: list[dict[str, object]] = []

    # 1. Short-gap ACT_SPEAK (140ms trailing gap, laptop room)
    w1 = synth_16k(rt, "ねえ、明日の午後って渋谷のほう雨降りそう？", "落ち着いた低めの声の男性", "自然な会話テンポで話す")
    m1 = mix_on_noise_bed(w1, lead_ms=35.0, trail_ms=140.0, profile=PROFILES["laptop_room"], rng=rng)
    p1 = OUT_DIR / "01_short_gap_speak.wav"
    save_pcm16_wav(p1, m1)
    manifest.append({"file": p1.name, "label": "ACT_SPEAK (140ms gap)", **measure_wav_stats(m1)})

    # 2. Hesitation Hard Negative ACT_LISTEN (continuous synthesis -> sliced at ~48% mid-clause + 280ms room tone)
    w2_full = synth_16k(
        rt,
        "えーと、明日の午後なんですけど、渋谷のほうって雨降りそうですかね？",
        "明るく澄んだ声の若い女性",
        "考え込みながら、途中で少し間を空けて話す",
    )
    cut2 = int(len(w2_full) * 0.46)
    w2_slice = fade_edges(w2_full[:cut2], fade_ms=15.0)
    m2 = mix_on_noise_bed(w2_slice, lead_ms=30.0, trail_ms=280.0, profile=PROFILES["laptop_room"], rng=rng)
    p2 = OUT_DIR / "02_hesitation_cut_listen.wav"
    save_pcm16_wav(p2, m2)
    manifest.append({"file": p2.name, "label": "ACT_LISTEN (mid-clause slice + 280ms pause)", **measure_wav_stats(m2)})

    # 3. Active mid-utterance cut ACT_LISTEN (end_sil = 0ms)
    w3_full = synth_16k(
        rt,
        "さっき駅前のカフェで友達と待ち合わせしてたら急に雨が降ってきてさ",
        "気さくな男子大学生の声",
        "テンポよく会話調で話す",
    )
    cut3 = int(len(w3_full) * 0.55)
    w3_slice = fade_edges(w3_full[:cut3], fade_ms=10.0)
    m3 = mix_on_noise_bed(w3_slice, lead_ms=25.0, trail_ms=0.0, profile=PROFILES["headset_clean"], rng=rng)
    p3 = OUT_DIR / "03_mid_word_listen.wav"
    save_pcm16_wav(p3, m3)
    manifest.append({"file": p3.name, "label": "ACT_LISTEN (active cut 0ms trail)", **measure_wav_stats(m3)})

    # Prepare AI echo source (tofu-v5)
    ai_echo = synth_16k(
        rt,
        "明日の渋谷は午前中が曇りで、午後三時ごろから弱い雨が降る予報ですよ。",
        None,
        "明るく自然な日常会話の口調",
        ref_embed=TOFU_SPEAKER if TOFU_SPEAKER.exists() else None,
    )

    # 4. EVT_PLAYING + ACT_LISTEN (AI echo + short user backchannel)
    w4 = synth_16k(rt, "うん、なるほどね", "優しく柔らかな大人の女性の声", "相手の話を聞きながら短く軽く相槌を打つ")
    m4 = mix_on_noise_bed(
        w4, lead_ms=180.0, trail_ms=120.0, profile=PROFILES["distant_room"], rng=rng, echo_src=ai_echo, echo_snr_db=10.0
    )
    p4 = OUT_DIR / "04_playing_backchannel_echo.wav"
    save_pcm16_wav(p4, m4)
    manifest.append({"file": p4.name, "label": "EVT_PLAYING + ACT_LISTEN (real echo + backchannel)", **measure_wav_stats(m4)})

    # 5. EVT_PLAYING + ACT_YIELD (AI echo + user barge-in)
    w5 = synth_16k(rt, "あ、ちょっと待って、それじゃなくて新宿のほう！", "張りのある元気な若い男性の声", "少し慌てて相手の話を遮るように話す")
    m5 = mix_on_noise_bed(
        w5, lead_ms=120.0, trail_ms=150.0, profile=PROFILES["laptop_room"], rng=rng, echo_src=ai_echo, echo_snr_db=9.0
    )
    p5 = OUT_DIR / "05_playing_bargein_echo.wav"
    save_pcm16_wav(p5, m5)
    manifest.append({"file": p5.name, "label": "EVT_PLAYING + ACT_YIELD (real echo + barge-in)", **measure_wav_stats(m5)})

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
