"""Stream 90s of a real YouTube Live chat into Lv1DuplexSessionManager and mix Tofu's live replies in stereo."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import time
import wave

import numpy as np

OUT_DIR = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_yt_chat")
IRODORI_CKPT = (
    r"C:\Users\tsuch\.cache\huggingface\hub\models--Aratako--Irodori-TTS-v5-Small-Quantized"
    r"\snapshots\7d55569c9b1c54fc2713a4cf93e8d7d21187b3f1\int8-weight-only\model.safetensors"
)
TOFU_SPEAKER = r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.speaker.safetensors"
MODEL_PATH = r"C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf"
MMPROJ_PATH = r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf"

STYLE_BY_MOTION = {
    "motion:smile": "楽しく相槌やツッコミを入れる明るい口調",
    "motion:perform": "ノリノリで少し茶目っ気のある口調",
    "motion:think": "少し面白がりながら落ち着いて返す口調",
    "motion:surprised": "驚いてツッコミを入れる口調",
}


def load_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16), wf.getframerate()


async def stage_run_lv1() -> None:
    from tofu_llm.demo.lv1_session import Lv1DuplexSessionManager
    from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine

    pcm16, sr = load_pcm16(OUT_DIR / "kou_16k.wav")
    chunk_samples = int(sr * 0.2)
    cfg = Lv1Config(model_path=MODEL_PATH, mmproj_path=MMPROJ_PATH, n_gpu_layers=99, n_ctx=8192)

    timeline: list[dict] = []
    with Lv1StreamingEngine(cfg) as engine:
        mgr = Lv1DuplexSessionManager(engine=engine)
        mgr.config.tts_backend = "off"
        mgr.config.temperature = 0.65
        mgr.config.top_p = 0.9
        mgr.config.max_tokens = 96
        mgr.config.auto_summary_reset = True
        mgr.config.summary_reset_seconds = 45.0

        async def noop_emit(m: dict) -> None:
            pass

        await mgr.start_audio_stream(emit=noop_emit, status="speaking", speaker="配信者")
        span_start_s = 0.0
        last_probe_s = 0.0
        quiet_chunks = 0
        total_chunks = len(pcm16) // chunk_samples

        for idx in range(total_chunks):
            t_s = (idx + 1) * 0.2
            ch = pcm16[idx * chunk_samples : (idx + 1) * chunk_samples]
            rms = float(np.sqrt(np.mean((ch.astype(np.float32) / 32768.0) ** 2)))
            b64 = base64.b64encode(ch.tobytes()).decode("ascii")
            await mgr.push_audio_chunk(b64, sample_rate=sr, is_wav=False)

            if rms < 0.015:
                quiet_chunks += 1
            else:
                quiet_chunks = 0

            span_dur = t_s - span_start_s
            # Probe on natural pause (>=1.0s quiet after >=5.0s) OR every 6.0s, or guard at 24s
            should_end_pause = quiet_chunks >= 5 and span_dur >= 5.0
            should_probe = (t_s - last_probe_s) >= 6.0 and span_dur >= 5.0
            should_guard = span_dur >= 24.0

            if should_end_pause or should_guard:
                events: list[dict] = []

                async def cap_emit(m: dict) -> None:
                    events.append(m)

                act = await mgr.end_audio_stream(emit=cap_emit, auto_silence_followup=False)
                if act and act.action != "listen" and act.plain_text.strip():
                    rec = {
                        "t_s": round(t_s, 2),
                        "trigger": "pause" if should_end_pause else "guard",
                        "action": act.action,
                        "thought": act.thought,
                        "plain_text": act.plain_text,
                        "tags": act.tags,
                        "kv_pos": int(engine.cur_pos),
                    }
                    timeline.append(rec)
                    print(f"[{t_s:5.1f}s] ({rec['trigger']}) TOFU [{act.action}]: {act.plain_text}")
                else:
                    th = act.thought if act else ""
                    print(f"[{t_s:5.1f}s] ({'pause' if should_end_pause else 'guard'}) listen | thought={th!r}")
                await mgr.start_audio_stream(emit=noop_emit, status="speaking", speaker="配信者")
                span_start_s = t_s
                last_probe_s = t_s
                quiet_chunks = 0
            elif should_probe:
                last_probe_s = t_s
                events = []

                async def cap_emit2(m: dict) -> None:
                    events.append(m)

                pr = await mgr.probe_audio_stream(emit=cap_emit2, max_tokens=64)
                if not pr.get("rolled_back"):
                    if pr.get("plain_text", "").strip():
                        rec = {
                            "t_s": round(t_s, 2),
                            "trigger": "mid_probe",
                            "action": pr["action"],
                            "thought": pr.get("thought", ""),
                            "plain_text": pr.get("plain_text", ""),
                            "tags": [],
                            "kv_pos": int(engine.cur_pos),
                        }
                        timeline.append(rec)
                        print(f"[{t_s:5.1f}s] (MID-PROBE SPEAK!) TOFU [{pr['action']}]: {pr['plain_text']}")
                    await mgr.start_audio_stream(emit=noop_emit, status="speaking", speaker="配信者")
                    span_start_s = t_s
                else:
                    print(f"[{t_s:5.1f}s] (probe rollback {pr.get('rollback_ms')}ms) listen | thought={pr.get('thought','')!r}")

        mgr.close()

    (OUT_DIR / "kou_tofu_timeline_v05.json").write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(timeline)} Tofu interjections -> {OUT_DIR / 'kou_tofu_timeline_v05.json'}")


def stage_mix_wav() -> None:
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    timeline = json.loads((OUT_DIR / "kou_tofu_timeline_v05.json").read_text(encoding="utf-8"))
    kou_pcm, sr = load_pcm16(OUT_DIR / "kou_48k.wav")
    kou = kou_pcm.astype(np.float32) / 32768.0
    # Normalize Kou to comfortable level
    r = float(np.sqrt(np.mean(kou ** 2))) if kou.size else 0.0
    if r > 1e-6:
        kou = kou * (0.12 / r)

    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=IRODORI_CKPT, model_device="cuda", model_precision="bf16")
    )

    # Stereo mix: Kou slightly Left (0.85, 0.55), Tofu slightly Right (0.55, 0.88)
    mix = np.zeros((len(kou) + sr * 4, 2), dtype=np.float32)
    mix[: len(kou), 0] = kou * 0.85
    mix[: len(kou), 1] = kou * 0.55

    last_tofu_end = 0
    for i, rec in enumerate(timeline, 1):
        text = rec["plain_text"].strip()
        if not text:
            continue
        tag = rec["tags"][0] if rec.get("tags") else "motion:smile"
        style = STYLE_BY_MOTION.get(tag, "楽しく相槌やツッコミを入れる明るい口調")
        res = rt.synthesize(
            SamplingRequest(text=text, ref_embed=TOFU_SPEAKER, style_caption=style, num_steps=16)
        )
        tw = res.audio.detach().float().cpu().numpy()
        if tw.ndim > 1:
            tw = tw.mean(axis=0)
        if int(res.sample_rate) != sr:
            n = max(1, int(round(len(tw) * sr / int(res.sample_rate))))
            tw = np.interp(
                np.linspace(0, 1, n, endpoint=False),
                np.linspace(0, 1, len(tw), endpoint=False),
                tw,
            ).astype(np.float32)
        tr = float(np.sqrt(np.mean(tw ** 2))) if tw.size else 0.0
        if tr > 1e-6:
            tw = tw * (0.16 / tr)

        start_idx = max(int(rec["t_s"] * sr), last_tofu_end + int(sr * 0.25))
        end_idx = start_idx + len(tw)
        if end_idx > len(mix):
            pad = np.zeros((end_idx - len(mix) + sr, 2), dtype=np.float32)
            mix = np.vstack([mix, pad])

        # Gentle sidechain ducking on Kou while Tofu speaks
        mix[start_idx:end_idx] *= 0.65
        mix[start_idx:end_idx, 0] += tw * 0.55
        mix[start_idx:end_idx, 1] += tw * 0.90
        last_tofu_end = end_idx
        print(f"  [{rec['t_s']:5.1f}s] mixed TOFU ({len(tw)/sr:.2f}s): {text}")

    mix = np.clip(mix[: max(len(kou), last_tofu_end + int(sr * 0.5))], -0.98, 0.98)
    out_wav = OUT_DIR / "kou_x_tofu_live_v05.wav"
    pcm = np.clip(np.round(mix * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Saved stereo live co-host WAV ({len(pcm)/sr:.2f}s, {sr}Hz stereo) -> {out_wav}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("run_lv1", "mix_wav"), required=True)
    args = ap.parse_args()
    if args.stage == "run_lv1":
        asyncio.run(stage_run_lv1())
    elif args.stage == "mix_wav":
        stage_mix_wav()


if __name__ == "__main__":
    main()
