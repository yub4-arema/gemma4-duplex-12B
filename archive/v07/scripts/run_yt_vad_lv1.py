"""Stream raw YouTube interview audio (yt_16k.wav) through energy VAD -> Lv1DuplexSessionManager."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import time
import wave

import numpy as np

OUT_DIR = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_interview")
IRODORI_CKPT = (
    r"C:\Users\tsuch\.cache\huggingface\hub\models--Aratako--Irodori-TTS-v5-Small-Quantized"
    r"\snapshots\7d55569c9b1c54fc2713a4cf93e8d7d21187b3f1\int8-weight-only\model.safetensors"
)
TOFU_SPEAKER = r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.speaker.safetensors"
MODEL_PATH = r"C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf"
MMPROJ_PATH = r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf"

STYLE_BY_MOTION = {
    "motion:smile": "丁寧で明るくハキハキとした口調",
    "motion:perform": "自信を持って堂々と話す口調",
    "motion:think": "少し考えながら誠実に答える口調",
    "motion:surprised": "少し驚きつつも丁寧に答える口調",
}


def load_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm, sr


def segment_by_vad(
    pcm16: np.ndarray,
    sr: int = 16000,
    start_offset_s: float = 20.0,
    chunk_ms: int = 200,
    rms_thresh: float = 0.015,
    end_silence_s: float = 1.4,
    min_speech_s: float = 1.2,
) -> list[tuple[float, float]]:
    """Detect interviewer speech segments from raw YouTube audio using 200ms RMS VAD."""
    chunk_samples = int(sr * chunk_ms / 1000)
    start_idx = int(start_offset_s * sr)
    segments: list[tuple[float, float]] = []

    in_speech = False
    seg_start_s = 0.0
    last_speech_s = 0.0

    for pos in range(start_idx, len(pcm16), chunk_samples):
        chunk = pcm16[pos : pos + chunk_samples].astype(np.float32) / 32768.0
        if chunk.size == 0:
            break
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        t_s = pos / sr

        if rms >= rms_thresh:
            if not in_speech:
                in_speech = True
                seg_start_s = max(start_offset_s, t_s - 0.2)
            last_speech_s = t_s + (chunk.size / sr)
        elif in_speech and (t_s - last_speech_s) >= end_silence_s:
            if (last_speech_s - seg_start_s) >= min_speech_s:
                segments.append((round(seg_start_s, 2), round(last_speech_s + 0.2, 2)))
            in_speech = False

    if in_speech and (last_speech_s - seg_start_s) >= min_speech_s:
        segments.append((round(seg_start_s, 2), round(last_speech_s + 0.2, 2)))
    return segments


async def stage_run_lv1() -> None:
    from tofu_llm.demo.lv1_session import Lv1DuplexSessionManager
    from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine

    pcm16, sr = load_wav_pcm16(OUT_DIR / "yt_16k.wav")
    segs = segment_by_vad(pcm16, sr=sr)
    print(f"VAD detected {len(segs)} interviewer speech segments in yt_16k.wav:")
    for i, (s, e) in enumerate(segs, 1):
        print(f"  seg_{i:02d}: {s:.2f}s .. {e:.2f}s ({e - s:.2f}s)")

    cfg = Lv1Config(model_path=MODEL_PATH, mmproj_path=MMPROJ_PATH, n_gpu_layers=99, n_ctx=8192)
    results = []
    chunk_samples = int(sr * 0.2)

    with Lv1StreamingEngine(cfg) as engine:
        mgr = Lv1DuplexSessionManager(engine=engine)
        mgr.config.tts_backend = "off"
        mgr.config.temperature = 0.6
        mgr.config.top_p = 0.9
        mgr.config.max_tokens = 192
        mgr.config.auto_summary_reset = True
        mgr.config.summary_reset_threshold = 6

        for i, (s, e) in enumerate(segs, 1):
            events: list[dict] = []

            async def emit(m: dict) -> None:
                events.append(m)

            t0 = time.perf_counter()
            await mgr.start_audio_stream(emit=emit, status="complete", speaker="面接官")
            seg_pcm = pcm16[int(s * sr) : int(e * sr)]
            for pos in range(0, len(seg_pcm), chunk_samples):
                ch = seg_pcm[pos : pos + chunk_samples]
                b64 = base64.b64encode(ch.tobytes()).decode("ascii")
                await mgr.push_audio_chunk(b64, sample_rate=sr, is_wav=False)
            act = await mgr.end_audio_stream(emit=emit, auto_silence_followup=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sum_ev = next((ev for ev in events if ev.get("type") == "summary_reset"), None)

            rec = {
                "id": f"yt_{i:02d}",
                "start_s": s,
                "end_s": e,
                "duration_s": round(e - s, 2),
                "action": act.action if act else None,
                "thought": act.thought if act else "",
                "plain_text": act.plain_text if act else "",
                "tags": act.tags if act else [],
                "elapsed_ms": round(dt_ms, 1),
                "kv_pos": int(engine.cur_pos),
                "summary_reset": sum_ev.get("summary") if sum_ev else None,
            }
            results.append(rec)
            print(f"[{rec['id']} {s:.1f}s-{e:.1f}s] ({dt_ms:.0f}ms, kv={engine.cur_pos}) TOFU [{rec['action']}]: {rec['plain_text']}")
            if sum_ev:
                print(f"  *** AUTO SUMMARY RESET *** -> {sum_ev.get('summary')!r} (kv={sum_ev.get('kv_pos')})")
        mgr.close()

    (OUT_DIR / "yt_results_v05.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(results)} turns -> {OUT_DIR / 'yt_results_v05.json'}")


def stage_build_wav() -> None:
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    results = json.loads((OUT_DIR / "yt_results_v05.json").read_text(encoding="utf-8"))
    yt_pcm48, sr = load_wav_pcm16(OUT_DIR / "yt_48k.wav")
    yt_f32 = yt_pcm48.astype(np.float32) / 32768.0

    def norm_rms(x: np.ndarray, target: float = 0.14) -> np.ndarray:
        r = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
        if r > 1e-6:
            x = x * (target / r)
        pk = float(np.max(np.abs(x))) if x.size else 0.0
        return (x * (0.95 / pk) if pk > 0.95 else x).astype(np.float32)

    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=IRODORI_CKPT, model_device="cuda", model_precision="bf16")
    )
    segments: list[np.ndarray] = []

    for rec in results:
        s, e = rec["start_s"], rec["end_s"]
        q_clip = norm_rms(yt_f32[int(s * sr) : int(e * sr)])
        segments.append(q_clip)
        segments.append(np.zeros(int(sr * 0.4), dtype=np.float32))

        ans = (rec.get("plain_text") or "").strip()
        if ans:
            tag = rec["tags"][0] if rec.get("tags") else "motion:smile"
            style = STYLE_BY_MOTION.get(tag, "丁寧で明るくハキハキとした口調")
            res = rt.synthesize(
                SamplingRequest(text=ans, ref_embed=TOFU_SPEAKER, style_caption=style, num_steps=16)
            )
            t_wav = res.audio.detach().float().cpu().numpy()
            if t_wav.ndim > 1:
                t_wav = t_wav.mean(axis=0)
            if int(res.sample_rate) != sr:
                n = max(1, int(round(len(t_wav) * sr / int(res.sample_rate))))
                t_wav = np.interp(
                    np.linspace(0, 1, n, endpoint=False),
                    np.linspace(0, 1, len(t_wav), endpoint=False),
                    t_wav,
                ).astype(np.float32)
            segments.append(norm_rms(t_wav))
            print(f"  [{rec['id']}] TOFU synthesized: {ans}")
        segments.append(np.zeros(int(sr * 0.6), dtype=np.float32))

    full = np.concatenate(segments)
    out_wav = OUT_DIR / "yt_tofu_interview_v05.wav"
    pcm = np.clip(np.round(full * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Saved real-YouTube interview WAV ({len(pcm)/sr:.2f}s, {sr}Hz) -> {out_wav}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("run_lv1", "build_wav"), required=True)
    args = ap.parse_args()
    if args.stage == "run_lv1":
        asyncio.run(stage_run_lv1())
    elif args.stage == "build_wav":
        stage_build_wav()


if __name__ == "__main__":
    main()
