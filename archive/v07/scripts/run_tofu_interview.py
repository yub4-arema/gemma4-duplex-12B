"""Run a 12-turn university entrance mock interview (Interviewer vs Tofu) on Lv1DuplexSessionManager."""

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

QUESTIONS = [
    ("q01", "それでは面接試験を始めます。まずはあなたの出身高校、受験番号、お名前をお願いします。"),
    ("q02", "はい、それではよろしくお願いします。ではまずは、あなたがこの学部を志望する理由から教えてください。"),
    ("q03", "はい、ありがとうございます。では、あなたがこの学部を志望する上で、この大学を選んだ理由を教えてください。"),
    ("q04", "はい、ありがとうございます。では次に、あなたが大学に入ってから学びたいことについて教えてください。"),
    ("q05", "はい、ありがとうございます。では、あなたは大学を卒業した後、どのような仕事に就きたいですか？"),
    ("q06", "はい、ありがとうございます。では続いて高校生活についてお伺いいたします。あなたが高校生活の中で一番力を入れたことは何か教えてください。"),
    ("q07", "はい、ありがとうございます。では次に、あなたの長所について教えてください。"),
    ("q08", "はい。では、あなたがその長所を活かせたと思う場面について教えていただけますか？"),
    ("q09", "はい、ありがとうございます。次に、あなたの短所を一つ挙げるとしたら、どのようなものでしょうか？"),
    ("q10", "はい、ありがとうございます。では、あなたはその短所をどのように克服したいと考えていますか？"),
    ("q11", "はい、ありがとうございます。では次に話は少し変わるんですけども、あなたが最近読んだ本や気になったニュースなど何かありますか？"),
    ("q12", "はい、ありがとうございます。では最後に、あなたの自己PRをお願いします。"),
]
OUTRO_TEXT = "はい、ありがとうございました。では以上で面接試験は終了となります。お疲れ様でした。"

STYLE_BY_MOTION = {
    "motion:smile": "丁寧で明るくハキハキとした口調",
    "motion:perform": "自信を持って堂々と話す口調",
    "motion:think": "少し考えながら誠実に答える口調",
    "motion:surprised": "少し驚きつつも丁寧に答える口調",
}


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr, ch = wf.getframerate(), wf.getnchannels()
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return (x.reshape(-1, ch).mean(axis=1) if ch > 1 else x), sr


def resample_1d(x: np.ndarray, s0: int, s1: int) -> np.ndarray:
    if s0 == s1 or x.size == 0:
        return x.astype(np.float32)
    n = max(1, int(round(len(x) * s1 / s0)))
    return np.interp(
        np.linspace(0.0, 1.0, n, endpoint=False),
        np.linspace(0.0, 1.0, len(x), endpoint=False),
        x,
    ).astype(np.float32)


def norm_rms(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    r = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    if r > 1e-6:
        x = x * (target_rms / r)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    return (x * (0.95 / pk) if pk > 0.95 else x).astype(np.float32)


def save_wav(path: Path, x: np.ndarray, sr: int) -> float:
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return float(len(pcm) / sr)


def stage_gen_questions() -> None:
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=IRODORI_CKPT, model_device="cuda", model_precision="bf16")
    )
    vc = "落ち着いた40代男性の大学面接官の声、丁寧で明瞭な発音、落ち着いたテンポ"
    for qid, text in QUESTIONS + [("outro", OUTRO_TEXT)]:
        res = rt.synthesize(
            SamplingRequest(text=text, voice_caption=vc, style_caption="丁寧で穏やかな面接官の口調", num_steps=16)
        )
        wav = res.audio.detach().float().cpu().numpy()
        if wav.ndim > 1:
            wav = wav.mean(axis=0)
        # Save both 48k (for final crisp dialogue) and 16k (for Lv.1 audio input)
        save_wav(OUT_DIR / f"{qid}_48k.wav", norm_rms(wav), int(res.sample_rate))
        dur = save_wav(OUT_DIR / f"{qid}_16k.wav", norm_rms(resample_1d(wav, int(res.sample_rate), 16000)), 16000)
        print(f"  [{qid}] {dur:.2f}s generated")


async def stage_run_lv1() -> None:
    from tofu_llm.demo.lv1_session import Lv1DuplexSessionManager
    from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine
    from tofu_llm.schema import StreamEvent, VoiceInput

    cfg = Lv1Config(model_path=MODEL_PATH, mmproj_path=MMPROJ_PATH, n_gpu_layers=99, n_ctx=8192)
    results = []
    with Lv1StreamingEngine(cfg) as engine:
        mgr = Lv1DuplexSessionManager(engine=engine)
        mgr.config.tts_backend = "off"
        mgr.config.temperature = 0.6
        mgr.config.top_p = 0.9
        mgr.config.max_tokens = 192
        mgr.config.auto_summary_reset = True
        mgr.config.summary_reset_threshold = 6  # trigger mid-interview after Q6

        for qid, qtext in QUESTIONS:
            events: list[dict] = []

            async def emit(m: dict) -> None:
                events.append(m)

            b64 = base64.b64encode((OUT_DIR / f"{qid}_16k.wav").read_bytes()).decode("ascii")
            t0 = time.perf_counter()
            act = await mgr.handle_event(
                StreamEvent(voice=VoiceInput(status="complete", speaker="面接官", text="", audio_path="__live__.wav")),
                emit=emit,
                next_audio_b64=b64,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sum_ev = next((e for e in events if e.get("type") == "summary_reset"), None)
            rec = {
                "id": qid,
                "question": qtext,
                "action": act.action if act else None,
                "thought": act.thought if act else "",
                "plain_text": act.plain_text if act else "",
                "tags": act.tags if act else [],
                "elapsed_ms": round(dt_ms, 1),
                "kv_pos": int(engine.cur_pos),
                "summary_reset": sum_ev.get("summary") if sum_ev else None,
            }
            results.append(rec)
            print(f"[{qid}] ({dt_ms:.0f}ms, kv={engine.cur_pos}) TOFU [{rec['action']}]: {rec['plain_text']}")
            if sum_ev:
                print(f"  *** AUTO SUMMARY RESET *** -> {sum_ev.get('summary')!r} (kv={sum_ev.get('kv_pos')})")
        mgr.close()

    (OUT_DIR / "interview_results_v05.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(results)} turns -> {OUT_DIR / 'interview_results_v05.json'}")


def stage_build_wav() -> None:
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    results = json.loads((OUT_DIR / "interview_results_v05.json").read_text(encoding="utf-8"))
    rt = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=IRODORI_CKPT, model_device="cuda", model_precision="bf16")
    )
    target_sr = 48000
    segments: list[np.ndarray] = []

    for rec in results:
        qid = rec["id"]
        q_wav, q_sr = load_wav(OUT_DIR / f"{qid}_48k.wav")
        q_wav = norm_rms(resample_1d(q_wav, q_sr, target_sr))
        segments.append(q_wav)
        segments.append(np.zeros(int(target_sr * 0.45), dtype=np.float32))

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
            t_wav = norm_rms(resample_1d(t_wav, int(res.sample_rate), target_sr))
            save_wav(OUT_DIR / f"tofu_{qid}.wav", t_wav, target_sr)
            segments.append(t_wav)
            print(f"  [{qid}] TOFU synthesized: {ans}")
        segments.append(np.zeros(int(target_sr * 0.65), dtype=np.float32))

    outro_wav, o_sr = load_wav(OUT_DIR / "outro_48k.wav")
    segments.append(norm_rms(resample_1d(outro_wav, o_sr, target_sr)))
    segments.append(np.zeros(int(target_sr * 0.5), dtype=np.float32))

    full = np.concatenate(segments)
    out_wav = OUT_DIR / "tofu_interview_v05.wav"
    dur = save_wav(out_wav, full, target_sr)
    print(f"Saved full interview WAV ({dur:.2f}s, {target_sr}Hz) -> {out_wav}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gen_q", "run_lv1", "build_wav"), required=True)
    args = ap.parse_args()
    if args.stage == "gen_q":
        stage_gen_questions()
    elif args.stage == "run_lv1":
        asyncio.run(stage_run_lv1())
    elif args.stage == "build_wav":
        stage_build_wav()


if __name__ == "__main__":
    main()
