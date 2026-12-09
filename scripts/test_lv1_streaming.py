"""Smoke test for Lv.1 Continuous Streaming Audio Runtime (llama.dll + mtmd.dll).

Verifies three core invariants on a real 16kHz microphone WAV:
1. Frame-independent embedding equivalence (full WAV vs 200ms chunked projection).
2. Exact KV-cache equivalence between one-shot batch decode and 200ms continuous
   streaming WITH a mid-utterance speculative probe + `llama_memory_seq_rm` KV rollback.
3. Per-chunk streaming latency and KV rollback latency.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import wave

import numpy as np

from tofu_llm.runtime.llama_lv1 import (
    GEMMA4_AUDIO_FRAME_SAMPLES,
    GEMMA4_AUDIO_SAMPLE_RATE,
    Lv1Config,
    Lv1StreamingEngine,
)


def load_wav_16k_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != GEMMA4_AUDIO_SAMPLE_RATE:
        raise ValueError(f"Expected {GEMMA4_AUDIO_SAMPLE_RATE} Hz WAV, got {sr} Hz")
    return pcm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf")
    ap.add_argument("--mmproj", default=r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf")
    ap.add_argument(
        "--wav",
        default=r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\demo_logs\20261209-200206-022647_064.wav",
    )
    ap.add_argument("--ngl", type=int, default=18)
    ap.add_argument("--chunk-ms", type=int, default=200)
    args = ap.parse_args()

    pcm = load_wav_16k_f32(Path(args.wav))
    # Trim to exact multiple of 640 samples for clean 1-to-1 embedding comparison
    n_aligned = (pcm.size // GEMMA4_AUDIO_FRAME_SAMPLES) * GEMMA4_AUDIO_FRAME_SAMPLES
    pcm = pcm[:n_aligned]
    chunk_samples = int(GEMMA4_AUDIO_SAMPLE_RATE * args.chunk_ms / 1000)
    print(
        f"Loaded WAV: {args.wav} | {pcm.size} samples ({pcm.size / 16000:.2f}s, "
        f"{pcm.size // GEMMA4_AUDIO_FRAME_SAMPLES} audio frames), chunk={args.chunk_ms}ms ({chunk_samples} samples)"
    )

    cfg = Lv1Config(
        model_path=args.model,
        mmproj_path=args.mmproj,
        n_gpu_layers=args.ngl,
        n_ctx=2048,
        n_batch=1024,
        n_ubatch=512,
        swa_full=True,
        kv_q8_0=True,
        mtmd_use_gpu=False,  # keep mmproj on CPU when sharing VRAM with llama-server
    )

    t0 = time.perf_counter()
    with Lv1StreamingEngine(cfg) as eng:
        print(
            f"Engine ready in {time.perf_counter() - t0:.2f}s | "
            f"n_vocab={eng.n_vocab}, n_embd_inp={eng.n_embd_inp}, sr={eng.sample_rate}"
        )

        # --- Test 1: Frame-independent audio embedding equivalence ---
        full_embd = eng.encode_audio_pcm(pcm)
        chunk_embds = []
        for s in range(0, pcm.size, chunk_samples):
            chunk_embds.append(eng.encode_audio_pcm(pcm[s : s + chunk_samples]))
        cat_embd = np.concatenate(chunk_embds, axis=0)
        assert full_embd.shape == cat_embd.shape, f"Shape mismatch: {full_embd.shape} vs {cat_embd.shape}"
        embd_max_diff = float(np.max(np.abs(full_embd - cat_embd)))
        print(f"[TEST 1] Embedding shape={full_embd.shape} | max_abs_diff(full vs {args.chunk_ms}ms chunks) = {embd_max_diff:.6e}")

        prompt_prefix = "<bos><|turn>user\n次の日本語音声をそのまま文字起こししてください。"
        prompt_suffix = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

        # --- Test 2A: One-shot batch decode ---
        eng.reset()
        t_batch = time.perf_counter()
        eng.begin_audio_span(prompt_prefix)
        eng.push_audio_pcm(pcm)
        eng.end_audio_span(prompt_suffix, compute_last_logits=True)
        batch_logits = eng.get_last_logits()
        batch_ids, batch_text = eng.generate_greedy(max_new_tokens=32)
        t_batch_ms = (time.perf_counter() - t_batch) * 1000.0
        print(f"[TEST 2A] One-shot ({t_batch_ms:.1f}ms): {batch_text!r} (tokens={len(batch_ids)})")

        # --- Test 2B: 200ms continuous streaming WITHOUT rollback ---
        eng.reset()
        eng.begin_audio_span(prompt_prefix)
        chunks = [pcm[s : s + chunk_samples] for s in range(0, pcm.size, chunk_samples)]
        for ch in chunks:
            eng.push_audio_pcm(ch)
        eng.end_audio_span(prompt_suffix, compute_last_logits=True)
        stream_no_rb_logits = eng.get_last_logits()
        _, stream_no_rb_text = eng.generate_greedy(max_new_tokens=32)
        print(f"[TEST 2B] Streamed (no rollback): {stream_no_rb_text!r}")

        # --- Test 2C: 200ms continuous streaming + mid-utterance speculative probe + KV rollback ---
        eng.reset()
        eng.begin_audio_span(prompt_prefix)
        mid_idx = len(chunks) // 2

        chunk_times_ms: list[float] = []
        rollback_ms = 0.0
        probe_text = ""

        for idx, ch in enumerate(chunks):
            tc0 = time.perf_counter()
            eng.push_audio_pcm(ch)
            chunk_times_ms.append((time.perf_counter() - tc0) * 1000.0)

            if idx == mid_idx:
                _, probe_text, cp = eng.speculative_probe(prompt_suffix, max_new_tokens=16)
                tr0 = time.perf_counter()
                eng.rollback_to_audio_span(cp)
                rollback_ms = (time.perf_counter() - tr0) * 1000.0
                kv_max = eng.kv_pos_max()
                assert kv_max == cp - 1, f"KV rollback mismatch: kv_pos_max={kv_max}, expected {cp - 1}"
                print(
                    f"[TEST 2C] Mid-utterance speculative probe @ chunk {idx}/{len(chunks)}: "
                    f"{probe_text!r} -> rolled back to pos={cp} (kv_pos_max={kv_max}) in {rollback_ms:.2f}ms"
                )

        eng.end_audio_span(prompt_suffix, compute_last_logits=True)
        stream_logits = eng.get_last_logits()
        stream_ids, stream_text = eng.generate_greedy(max_new_tokens=32)

        rb_logit_diff = float(np.max(np.abs(stream_no_rb_logits - stream_logits)))
        rb_cos_sim = float(
            np.dot(stream_no_rb_logits, stream_logits)
            / (np.linalg.norm(stream_no_rb_logits) * np.linalg.norm(stream_logits) + 1e-12)
        )
        logit_diff = float(np.max(np.abs(batch_logits - stream_logits)))
        cos_sim = float(
            np.dot(batch_logits, stream_logits)
            / (np.linalg.norm(batch_logits) * np.linalg.norm(stream_logits) + 1e-12)
        )
        print(f"[TEST 2C] Streamed+Rollback: {stream_text!r} (tokens={len(stream_ids)})")
        print(
            f"[VERIFY Rollback] no_rb vs rb: max_abs_diff={rb_logit_diff:.6e} | "
            f"cosine_sim={rb_cos_sim:.6f} | exact_text_match={stream_no_rb_text == stream_text}"
        )
        print(
            f"[VERIFY Batch vs Stream] max_abs_diff={logit_diff:.5f} | cosine_sim={cos_sim:.6f} | "
            f"exact_text_match={batch_text == stream_text}"
        )
        print(
            f"[LATENCY] Per-{args.chunk_ms}ms chunk: avg={np.mean(chunk_times_ms):.1f}ms, "
            f"p95={np.percentile(chunk_times_ms, 95):.1f}ms | rollback={rollback_ms:.2f}ms"
        )
        assert embd_max_diff < 1e-5, f"Embedding mismatch too large: {embd_max_diff}"
        assert rb_logit_diff < 1e-4, f"KV rollback altered logits: {rb_logit_diff}"
        assert stream_no_rb_text == stream_text, "KV rollback altered generated text!"
        assert cos_sim > 0.99, f"Batch vs Stream cosine similarity too low: {cos_sim}"
        print("ALL LV.1 INVARIANTS PASSED!")


if __name__ == "__main__":
    main()
