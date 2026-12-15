"""Gate 0 RTX 5070 Ti live verification: Gemma 4 Q4_0 (`n_ctx=8192`) + Irodori-TTS v5 co-residency.

Verifies:
1. Co-resident GPU launch with `irodori-tts-v5:q8_0` (`speech.exe serve`) warmed up.
2. Exact control token ID bijection on the loaded GGUF model.
3. Streaming 240 ms chunks + rollback causal match vs single-shot batch encoding.
4. P0-1 (`ACT_SPEAK` decode before text) + `FORBIDDEN_GEN_IDS` (including `◯/○/●`) zero leak.
5. 20-tick 240 ms probe + rollback latency (Gate 0 requires median < 45 ms) + `nvidia-smi` VRAM.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# Frozen assets: read-only. Nothing in v091 writes below this directory (`tests/test_v09_frozen.py`).
V09_ROOT = REPO_ROOT / "v09"
V091_ROOT = REPO_ROOT / "v091"
V09_SRC = V091_ROOT / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    EVT_LISTENING,
    TURN_END,
    HistoryTurn,
    PromptBuilder,
    build_forbidden_gen_ids,
    sample_next_token,
)

SPEECH_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp" / "current" / "speech.exe"
TOFU_VOICE_PRIMARY = Path(r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.voice.gguf")
TOFU_VOICE_FALLBACK = REPO_ROOT / "v08_1" / "work" / "voices" / "ai_tofu_v5.voice.gguf"
MODEL_PATH = Path(r"C:\Users\tsuch\models\gemma-4-12b-it-qat-q4_0.gguf")
MMPROJ_PATH = Path(r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf")
SAMPLE_WAV = V09_ROOT / "work" / "audio_check_pack" / "wavs_f32" / "01_speak_synth" / "spk_s_00.wav"
REPORT_PATH = V091_ROOT / "work" / "gate0_report.json"


def _query_nvidia_smi() -> dict[str, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
        encoding="utf-8",
    ).strip().splitlines()[0]
    used, total, free = [int(x.strip()) for x in out.split(",")]
    return {"used_mib": used, "total_mib": total, "free_mib": free}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _load_test_pcm(n_frames: int = 60) -> np.ndarray:
    need = n_frames * AUDIO_FRAME_SAMPLES
    if SAMPLE_WAV.exists():
        wav = dsp.read_wav_16k(SAMPLE_WAV)
        if wav.size >= need:
            return dsp.ensure_comfort_floor(wav[:need], np.random.default_rng(7))
    t = np.arange(need, dtype=np.float32) / dsp.SAMPLE_RATE
    synth = (0.12 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    return dsp.ensure_comfort_floor(synth, np.random.default_rng(7))


def _start_irodori_tts(port: int = 18091) -> tuple[subprocess.Popen, str]:
    voice_path = TOFU_VOICE_PRIMARY if TOFU_VOICE_PRIMARY.exists() else TOFU_VOICE_FALLBACK
    cmd = [str(SPEECH_EXE), "serve", "irodori-tts-v5", "--device", "gpu", "--port", str(port)]
    use_voice = False
    if voice_path.exists():
        cmd.extend(["--add-voice", f"tofu={voice_path}", "--voice", "tofu"])
        use_voice = True
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    base = f"http://127.0.0.1:{port}"
    for _ in range(180):
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"speech.exe exited early ({proc.returncode}): {err[:400]}")
        try:
            r = httpx.get(f"{base}/health", timeout=2.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Timed out waiting for speech.exe TTS server")

    model_id = httpx.get(f"{base}/v1/models", timeout=5.0).json()["data"][0]["id"]
    warm = httpx.post(
        f"{base}/v1/audio/speech",
        json={"model": model_id, "input": "こんにちは、テストです。", "voice": "tofu" if use_voice else "none", "response_format": "wav"},
        timeout=60.0,
    )
    if warm.status_code != 200:
        proc.kill()
        raise RuntimeError(f"TTS warmup failed ({warm.status_code}): {warm.text[:200]}")
    return proc, model_id


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    vram_baseline = _query_nvidia_smi()
    tts_proc = None
    eng = None
    try:
        tts_proc, tts_model = _start_irodori_tts()
        vram_with_tts = _query_nvidia_smi()

        cfg = EngineConfig(
            model_path=str(MODEL_PATH),
            mmproj_path=str(MMPROJ_PATH),
            n_ctx=8192,
            kv_q8_0=True,
            swa_full=True,
            require_patched_tokens=False,  # Base IT GGUF is unpatched; bijection is still verified strictly.
        )
        eng = Gemma4AudioEngine(cfg)
        vram_co_resident = _query_nvidia_smi()

        pb = PromptBuilder(eng.tokenize)
        sys_txt = "あなたは丁寧で親しみやすい日本語の音声対話AIです。1〜2文で短く答えてください。"
        history = [HistoryTurn(user_text="今日の天気はどう？", ai_text="いい天気ですね！お出かけ日和です。")]
        prefix = pb.build_prefix_ids(sys_txt, history)
        open_ids = pb.build_audio_turn_open_ids(EVT_LISTENING)
        tail_ids = pb.build_probe_tail_ids()
        pcm = _load_test_pcm(n_frames=60)  # 2.4 s = 10 x 6 frames

        # 1. Causal consistency: streaming 6-frame ticks + probe + rollback vs one-shot batch
        eng.reset()
        eng.decode_tokens(prefix, compute_last_logits=False)
        eng.open_audio_span(open_ids)
        step = 6 * AUDIO_FRAME_SAMPLES
        for tick in range(10):
            eng.push_audio_pcm(pcm[tick * step : (tick + 1) * step])
            saved_n = eng.audio_span_tokens
            audio_pos = eng.checkpoint()
            eng.close_audio_span(tail_ids, compute_last_logits=True)
            if tick < 9:
                eng.rollback(audio_pos)
                eng.in_audio_span = True
                eng.audio_span_tokens = saved_n
        logits_stream = eng.get_last_logits()

        eng.reset()
        eng.decode_tokens(prefix, compute_last_logits=False)
        eng.open_audio_span(open_ids)
        eng.push_audio_pcm(pcm)
        eng.close_audio_span(tail_ids, compute_last_logits=True)
        logits_batch = eng.get_last_logits()

        top1_stream = int(np.argmax(logits_stream))
        top1_batch = int(np.argmax(logits_batch))
        cosine = _cosine_sim(logits_stream, logits_batch)
        max_diff = float(np.max(np.abs(logits_stream - logits_batch)))
        causal_pass = (top1_stream == top1_batch) and (cosine >= 0.999)

        # 2. P0-1 + Forbidden generation test
        forbidden = build_forbidden_gen_ids(eng.tokenize, eng.vocab_size)
        forbidden_set = set(int(x) for x in forbidden.tolist())
        eng.decode_tokens([ACT_SPEAK], compute_last_logits=True)
        gen_ids: list[int] = []
        rng = np.random.default_rng(42)
        for _ in range(32):
            tok = sample_next_token(
                eng.get_last_logits(),
                forbidden_ids=forbidden,
                temperature=0.6,
                top_p=0.9,
                recent_token_ids=gen_ids,
                rng=rng,
            )
            if tok == TURN_END or eng.is_eog(tok):
                break
            gen_ids.append(tok)
            eng.decode_tokens([tok], compute_last_logits=True)
        gen_text = eng.detokenize(gen_ids, special=False)
        leaked_ids = [tid for tid in gen_ids if tid in forbidden_set]
        leaked_chars = [ch for ch in ("◯", "○", "●") if ch in gen_text]
        gen_pass = (len(leaked_ids) == 0) and (len(leaked_chars) == 0)

        # 3. 20-tick 240 ms probe + rollback latency benchmark under Q4_0 + Irodori co-residency
        eng.reset()
        eng.decode_tokens(prefix, compute_last_logits=False)
        eng.open_audio_span(open_ids)
        tick_ms: list[float] = []
        for tick in range(20):
            chunk = pcm[(tick % 10) * step : ((tick % 10) + 1) * step]
            t0 = time.perf_counter()
            eng.push_audio_pcm(chunk)
            saved_n = eng.audio_span_tokens
            audio_pos = eng.checkpoint()
            eng.close_audio_span(tail_ids, compute_last_logits=True)
            _ = eng.get_last_logits()
            eng.rollback(audio_pos)
            eng.in_audio_span = True
            eng.audio_span_tokens = saved_n
            tick_ms.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(tick_ms))
        p95_ms = float(np.percentile(tick_ms, 95))
        latency_pass = med_ms < 45.0

        report = {
            "tts_model": tts_model,
            "vram_baseline": vram_baseline,
            "vram_with_tts": vram_with_tts,
            "vram_co_resident": vram_co_resident,
            "tokenizer_status": eng.tokenizer_status,
            "causal_check": {
                "top1_stream": top1_stream,
                "top1_batch": top1_batch,
                "cosine_sim": round(cosine, 6),
                "max_abs_diff": round(max_diff, 5),
                "pass": causal_pass,
            },
            "gen_check": {
                "n_tokens": len(gen_ids),
                "leaked_ids": leaked_ids,
                "leaked_chars": leaked_chars,
                "preview": gen_text[:120],
                "pass": gen_pass,
            },
            "probe_latency_240ms": {
                "median_ms": round(med_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "min_ms": round(float(min(tick_ms)), 2),
                "max_ms": round(float(max(tick_ms)), 2),
                "all_ms": [round(x, 2) for x in tick_ms],
                "pass": latency_pass,
            },
            "gate0_pass": bool(causal_pass and gen_pass and latency_pass),
        }
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["gate0_pass"] else 1
    finally:
        if eng is not None:
            eng.close()
        if tts_proc is not None and tts_proc.poll() is None:
            tts_proc.terminate()
            try:
                tts_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tts_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
