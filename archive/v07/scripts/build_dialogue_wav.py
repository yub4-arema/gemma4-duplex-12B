"""Synthesize Tofu's replies with Irodori-TTS (tofu-v5 speaker) and stitch a listenable dialogue WAV."""

from __future__ import annotations

import json
from pathlib import Path
import time
import wave

import numpy as np
import torch

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
)

STYLE_BY_MOTION = {
    "motion:smile": "明るく親しみやすい笑顔の口調",
    "motion:perform": "少し茶目っ気があって楽しげな口調",
    "motion:think": "少し考えながら丁寧に答える口調",
}


def load_wav_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return pcm, sr


def resample_1d(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or wav.size == 0:
        return wav.astype(np.float32)
    n_out = max(1, int(round(len(wav) * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def normalize_rms(wav: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
    if rms > 1e-6:
        wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.95:
        wav = wav * (0.95 / peak)
    return wav.astype(np.float32)


def save_pcm16_wav(path: Path, wav: np.ndarray, sr: int) -> float:
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16) / sr)


def main() -> None:
    out_dir = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_conv_test")
    results = json.loads((out_dir / "conv_results_v05.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    ckpt = Path(
        r"C:\Users\tsuch\.cache\huggingface\hub\models--Aratako--Irodori-TTS-v5-Small-Quantized"
        r"\snapshots\7d55569c9b1c54fc2713a4cf93e8d7d21187b3f1\int8-weight-only\model.safetensors"
    )
    tofu_speaker = Path(r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.speaker.safetensors")
    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=str(ckpt), model_device="cuda", model_precision="bf16")
    )
    print(f"Irodori-TTS loaded in {time.perf_counter() - t0:.2f}s | speaker={tofu_speaker.name}")

    target_sr: int | None = None
    segments: list[np.ndarray] = []

    for item in results:
        turn_id = item["turn_id"]
        user_wav_path = out_dir / f"{turn_id}.wav"
        user_wav, user_sr = load_wav_float(user_wav_path)

        sf = item.get("silence_followup")
        parsed = sf["parsed"] if (sf and sf["parsed"].get("plain_text")) else item["response"]
        reply_text = parsed.get("plain_text", "").strip()
        motion_tag = next(
            (s["value"] for s in parsed.get("segments", []) if s.get("kind") == "tag"),
            "motion:smile",
        )
        style_caption = STYLE_BY_MOTION.get(motion_tag, "明るく親しみやすい日常会話の口調")

        ts = time.perf_counter()
        res = rt.synthesize(
            SamplingRequest(
                text=reply_text,
                ref_embed=str(tofu_speaker),
                style_caption=style_caption,
                num_steps=16,
            )
        )
        tofu_wav = res.audio.detach().float().cpu().numpy()
        if tofu_wav.ndim > 1:
            tofu_wav = tofu_wav.mean(axis=0)
        if target_sr is None:
            target_sr = int(res.sample_rate)

        tofu_wav = normalize_rms(resample_1d(tofu_wav, int(res.sample_rate), target_sr))
        tofu_out = out_dir / f"tofu_{turn_id.split('_')[-1]}.wav"
        tofu_dur = save_pcm16_wav(tofu_out, tofu_wav, target_sr)
        print(
            f"  [{turn_id}] TOFU ({tofu_dur:.2f}s in {time.perf_counter() - ts:.2f}s, {motion_tag}): {reply_text}"
        )

        user_rs = normalize_rms(resample_1d(user_wav, user_sr, target_sr))
        # Natural pause: 0.45s after silence-followup turn, 0.30s otherwise; 0.65s between turns
        pause_after_user = np.zeros(int(target_sr * (0.45 if sf else 0.30)), dtype=np.float32)
        pause_after_tofu = np.zeros(int(target_sr * 0.65), dtype=np.float32)

        segments.extend([user_rs, pause_after_user, tofu_wav, pause_after_tofu])

    assert target_sr is not None
    full_dialogue = np.concatenate(segments)
    dialogue_path = out_dir / "dialogue_v05.wav"
    total_dur = save_pcm16_wav(dialogue_path, full_dialogue, target_sr)
    print(f"Saved full dialogue WAV ({total_dur:.2f}s, {target_sr}Hz) -> {dialogue_path}")


if __name__ == "__main__":
    main()
