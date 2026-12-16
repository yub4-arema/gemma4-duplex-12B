"""Generate realistic multi-turn user audio clips with Irodori-TTS v5 Small for Lv.1 duplex testing."""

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
    download_hf_checkpoint,
)

TURNS = [
    {
        "id": "turn_01",
        "text": "あ、トウフちゃんこんばんは！今こっちの声ちゃんと聞こえてる？",
        "style": "親しみやすく明るく話しかける",
        "probe_at_ratio": None,
    },
    {
        "id": "turn_02",
        "text": "えっとね、今日スーパーでめちゃくちゃ美味しそうなイチゴを見つけてさ、思わず二パックも買っちゃったんだけど、なんかおすすめの食べ方ってある？",
        "style": "自然な雑談口調、少し楽しそうに",
        "probe_at_ratio": 0.45,  # mid-utterance speculative probe + KV rollback test
    },
    {
        "id": "turn_03",
        "text": "いやほんと、練乳かけるのもいいけど、そのまま食べてもめっちゃ甘くてびっくりしたよ。",
        "style": "共感しながらリラックスした口調で",
        "probe_at_ratio": None,
    },
    {
        "id": "turn_04",
        "text": "そういえば明日の東京の天気って晴れだっけ？洗濯物外に干したいんだけど。",
        "style": "ふと思い出して質問する口調で",
        "probe_at_ratio": 0.50,
    },
    {
        "id": "turn_05",
        "text": "あ、ごめん、それより今何時だっけ？",
        "style": "少し慌てて割り込むように",
        "probe_at_ratio": None,
    },
]


def save_16k_mono_wav(path: Path, audio: torch.Tensor, sr: int) -> float:
    wav = audio.detach().float().cpu().numpy()
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    if sr != 16000:
        n_out = max(1, int(round(len(wav) * 16000 / sr)))
        x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        wav = np.interp(x_new, x_old, wav).astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.98:
        wav = wav * (0.98 / peak)
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16) / 16000.0)


def main() -> None:
    out_dir = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_conv_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ckpt = Path(
        r"C:\Users\tsuch\.cache\huggingface\hub\models--Aratako--Irodori-TTS-v5-Small-Quantized"
        r"\snapshots\7d55569c9b1c54fc2713a4cf93e8d7d21187b3f1\int8-weight-only\model.safetensors"
    )
    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=str(ckpt), model_device="cuda", model_precision="bf16")
    )
    print(f"Irodori-TTS v5 Small loaded in {time.perf_counter() - t0:.2f}s")

    voice_caption = "落ち着いた20代男性の声、自然な日常会話、明瞭な発音"
    manifest = []
    for item in TURNS:
        ts = time.perf_counter()
        res = rt.synthesize(
            SamplingRequest(
                text=item["text"],
                voice_caption=voice_caption,
                style_caption=item["style"],
                num_steps=16,
            )
        )
        wav_path = out_dir / f"{item['id']}.wav"
        dur_s = save_16k_mono_wav(wav_path, res.audio, res.sample_rate)
        dt = time.perf_counter() - ts
        print(f"  [{item['id']}] {dur_s:.2f}s audio generated in {dt:.2f}s -> {wav_path.name}")
        manifest.append(
            {
                **item,
                "wav_path": str(wav_path),
                "duration_s": round(dur_s, 3),
                "voice_caption": voice_caption,
            }
        )

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(manifest)} turns to {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
