"""Render a ~25-30s continuous 2-speaker Japanese full-duplex pilot conversation WAV.

Run inside Irodori-TTS uv environment:
  uv run --no-sync --project C:\\Users\\tsuch\\dev\\tofu\\Irodori-TTS python ^
    C:\\Users\\tsuch\\dev\\tofu\\tofu-llm\\v08\\scripts\\pilot_conv_v08.py
"""

from __future__ import annotations

import json
from math import gcd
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
from lib_acoustics import PROFILES, SR, apply_synth_rir, band_limit, fade_edges, normalize_rms, pink_noise, save_pcm16_wav, trim_tts_edges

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
        g = gcd(src_sr, SR)
        wav = resample_poly(wav, SR // g, src_sr // g).astype(np.float32)
    return trim_tts_edges(wav, margin_ms=15.0)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261210)
    prof = PROFILES["laptop_room"]

    ckpt = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only")
    t0 = time.perf_counter()
    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=ckpt, model_device="cuda", model_precision="bf16", codec_device="cuda", codec_precision="bf16")
    )
    print(f"Irodori-TTS loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    user_cap = "気さくな男子大学生の声"
    ai_ref = TOFU_SPEAKER if TOFU_SPEAKER.exists() else None

    # Synthesize all segments
    u1_full = synth_16k(rt, "えーと、明日の午後なんですけど、渋谷のほうって雨降りそうですかね？", user_cap, "少し考え込みながら、自然な会話調で話す")
    # Split u1 into hesitation prefix + continuation (cleanly trimmed at cut)
    split1 = int(len(u1_full) * 0.45)
    u1a = trim_tts_edges(fade_edges(u1_full[:split1], 12.0), margin_ms=5.0)
    u1b = trim_tts_edges(fade_edges(u1_full[split1:], 12.0), margin_ms=5.0)

    a1 = synth_16k(rt, "明日の渋谷は午前中が曇りで、午後三時ごろから弱い雨が降る予報ですよ。", None, "明るく自然な日常会話の口調", ai_ref)
    u2_bc = synth_16k(rt, "うん、なるほど", user_cap, "相手の話を聞きながら短く軽く相槌を打つ")
    a2_full = synth_16k(rt, "あと夕方からは風も少し強くなるみたいなので、お出かけなら", None, "明るく自然な日常会話の口調", ai_ref)
    u3_barge = synth_16k(rt, "あ、ごめん、それじゃなくて新宿のほうだった！", user_cap, "少し慌てて相手の話を遮るように話す")
    a3 = synth_16k(rt, "あ、新宿ですね！新宿も午後三時ごろから小雨の予報です。", None, "テンポよく親切に答える口調", ai_ref)
    u4 = synth_16k(rt, "そっか、ありがとう！じゃあ折りたたみ持ってくよ", user_cap, "軽くお礼を言う自然な口調")
    a4 = synth_16k(rt, "はい、お気をつけて！", None, "明るく爽やかに答える口調", ai_ref)

    # Build timeline events (start_sample, role, wav, label)
    events: list[tuple[int, str, np.ndarray, str]] = []
    cur = int(0.4 * SR)

    def add_ev(start_s: int, role: str, w: np.ndarray, label: str) -> int:
        events.append((start_s, role, w, label))
        return start_s + len(w)

    # 1. User hesitation (270ms internal pause -> AI waits ACT_LISTEN) -> continuation
    cur = add_ev(cur, "user", u1a, "User: 「えーと、明日の午後なんですけど、」 (言い淀み)")
    cur += int(0.27 * SR)  # 270ms pause where AI MUST wait (ACT_LISTEN)
    cur = add_ev(cur, "user", u1b, "User: 「渋谷のほうって雨降りそうですかね？」")

    # 2. Fast AI turn-taking (150ms gap -> ACT_SPEAK) + User backchannel overlap (ACT_LISTEN)
    cur += int(0.15 * SR)
    a1_start = cur
    a1_end = add_ev(a1_start, "ai", a1, "AI (150ms応答): 「明日の渋谷は午前中が曇りで…」")
    bc_start = a1_start + int(len(a1) * 0.45)
    add_ev(bc_start, "user", u2_bc, "User (再生中相槌): 「うん、なるほど」 -> AI止まらず継続")

    # 3. AI continues -> User barges in -> AI yields 140ms into barge-in
    a2_start = a1_end + int(0.10 * SR)
    barge_start = a2_start + int(0.95 * SR)
    a2_cut = trim_tts_edges(fade_edges(a2_full[: int(0.95 * SR) + int(0.14 * SR)], 20.0), margin_ms=0.0)
    add_ev(a2_start, "ai", a2_cut, "AI: 「あと夕方からは風も少し…」 -> 割込で停止(ACT_YIELD)")
    barge_end = add_ev(barge_start, "user", u3_barge, "User (割り込み): 「あ、ごめん、それじゃなくて新宿のほうだった！」")

    # 4. Fast AI recovery (160ms gap) -> User wrap-up -> AI wrap-up (140ms gap)
    a3_start = barge_end + int(0.16 * SR)
    a3_end = add_ev(a3_start, "ai", a3, "AI (160ms応答): 「あ、新宿ですね！新宿も…」")
    u4_start = a3_end + int(0.18 * SR)
    u4_end = add_ev(u4_start, "user", u4, "User: 「そっか、ありがとう！じゃあ折りたたみ持ってくよ」")
    a4_start = u4_end + int(0.14 * SR)
    a4_end = add_ev(a4_start, "ai", a4, "AI (140ms応答): 「はい、お気をつけて！」")

    total_n = a4_end + int(0.6 * SR)
    bed = band_limit(pink_noise(total_n, rng), 60.0, prof.lp_hz)
    bed = normalize_rms(bed, 0.0040)
    mix = bed.copy()

    timeline_log = []
    for st, role, w, label in events:
        if role == "user":
            sp = band_limit(w, prof.hp_hz, prof.lp_hz)
            sp = apply_synth_rir(sp, prof.rt60_s, prof.wet, rng)
            sp = normalize_rms(sp, 0.070)
        else:
            sp = band_limit(w, 85.0, 7200.0)
            sp = normalize_rms(sp, 0.068)
        end = min(total_n, st + len(sp))
        mix[st:end] += sp[: end - st]
        timeline_log.append({"start_s": round(st / SR, 2), "end_s": round(end / SR, 2), "role": role, "label": label})

    pk = float(np.max(np.abs(mix)))
    if pk > 0.92:
        mix *= 0.92 / pk

    out_wav = OUT_DIR / "06_full_conversation_v08_pilot.wav"
    save_pcm16_wav(out_wav, mix)
    (OUT_DIR / "06_timeline.json").write_text(json.dumps(timeline_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED {out_wav} ({total_n / SR:.2f}s)")
    print(json.dumps(timeline_log, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
