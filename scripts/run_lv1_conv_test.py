"""End-to-end multi-turn Lv.1 continuous streaming full-duplex conversation test.

Feeds Irodori-TTS synthesized user utterances in 200ms chunks into a single live
KV cache (`Lv1StreamingEngine`), executes mid-utterance speculative probes with
`llama_memory_seq_rm` KV rollback, and logs parsed thoughts, actions, tags,
tool calls, and latencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import wave

import numpy as np

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS, EVAL_HELD_OUT_PERSONAS
from tofu_llm.protocol import (
    BOS_TOKEN,
    MODEL_THOUGHT_PREFIX,
    TURN_END,
    TURN_START,
    StreamResponseParser,
    Tokens,
    render_system_turn,
)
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
    if sw != 2 or sr != GEMMA4_AUDIO_SAMPLE_RATE:
        raise ValueError(f"Expected 16kHz PCM16 WAV, got sr={sr}, sw={sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm


def parse_duplex_output(raw_text: str) -> dict:
    parser = StreamResponseParser()
    parser.push(raw_text)
    parser.flush()
    action = parser.to_model_action()
    return {
        "action": action.action,
        "thought": action.thought,
        "plain_text": action.plain_text,
        "segments": [s.model_dump() for s in action.segments],
        "tool_calls": [tc.model_dump() for tc in action.tool_calls],
        "raw": raw_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf")
    ap.add_argument("--mmproj", default=r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf")
    ap.add_argument(
        "--manifest",
        default=r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_conv_test\manifest.json",
    )
    ap.add_argument(
        "--out",
        default=r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_conv_test\conv_results_v05.json",
    )
    ap.add_argument("--ngl", type=int, default=16)
    ap.add_argument("--chunk-ms", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    # Held-out persona #1 is 調咲トウフ
    persona = EVAL_HELD_OUT_PERSONAS[1]
    system_prompt = BOS_TOKEN + render_system_turn(
        persona_prompt=persona.prompt,
        available_tags=persona.tags,
        available_tools=DEFAULT_TRAIN_TOOLS,
    )

    cfg = Lv1Config(
        model_path=args.model,
        mmproj_path=args.mmproj,
        n_gpu_layers=args.ngl,
        n_ctx=4096,
        n_batch=1024,
        n_ubatch=512,
        swa_full=True,
        kv_q8_0=True,
        mtmd_use_gpu=False,
        quiet=True,
    )

    chunk_samples = int(GEMMA4_AUDIO_SAMPLE_RATE * args.chunk_ms / 1000)
    results = []

    t0 = time.perf_counter()
    with Lv1StreamingEngine(cfg) as eng:
        print(f"Lv.1 Engine ready in {time.perf_counter() - t0:.2f}s | persona={persona.name}")
        tsys = time.perf_counter()
        n_sys = eng.decode_text(system_prompt, add_special=False, parse_special=True)
        print(f"System prompt prefilled: {n_sys} tokens in {(time.perf_counter() - tsys) * 1000:.1f}ms")
        print("=" * 72)

        for item in manifest:
            pcm = load_wav_16k_f32(Path(item["wav_path"]))
            chunks = [pcm[s : s + chunk_samples] for s in range(0, pcm.size, chunk_samples)]
            probe_ratio = item.get("probe_at_ratio")
            probe_idx = int(len(chunks) * probe_ratio) if probe_ratio is not None else -1

            # Open user turn with VOICE_SPEAKING when probing mid-utterance, else VOICE_COMPLETE
            voice_tok = Tokens.VOICE_SPEAKING if probe_idx >= 0 else Tokens.VOICE_COMPLETE
            eng.begin_audio_span(f"{TURN_START}user\n{voice_tok}")

            chunk_ms_list: list[float] = []
            probe_info = None

            for idx, ch in enumerate(chunks):
                tc0 = time.perf_counter()
                eng.push_audio_pcm(ch)
                chunk_ms_list.append((time.perf_counter() - tc0) * 1000.0)

                if idx == probe_idx:
                    tp0 = time.perf_counter()
                    _, probe_raw, cp = eng.speculative_probe(
                        f"{TURN_END}\n{MODEL_THOUGHT_PREFIX}", max_new_tokens=48
                    )
                    probe_ms = (time.perf_counter() - tp0) * 1000.0
                    parsed_probe = parse_duplex_output(probe_raw)
                    tr0 = time.perf_counter()
                    eng.rollback_to_audio_span(cp)
                    rb_ms = (time.perf_counter() - tr0) * 1000.0
                    probe_info = {
                        "at_chunk": idx,
                        "total_chunks": len(chunks),
                        "probe_ms": round(probe_ms, 1),
                        "rollback_ms": round(rb_ms, 3),
                        "parsed": parsed_probe,
                    }
                    print(
                        f"  [MID-PROBE @ {idx}/{len(chunks)}] action={parsed_probe['action']} | "
                        f"thought={parsed_probe['thought']!r} | text={parsed_probe['plain_text']!r} "
                        f"(probe={probe_ms:.0f}ms, rollback={rb_ms:.2f}ms)"
                    )

            # Finish utterance and generate reply directly from live KV cache (zero audio re-prefill!)
            t_resp0 = time.perf_counter()
            eng.end_audio_span(f"{TURN_END}\n{MODEL_THOUGHT_PREFIX}", compute_last_logits=True)
            t_ttft_ms = (time.perf_counter() - t_resp0) * 1000.0
            gen_ids, gen_raw = eng.generate_greedy(max_new_tokens=args.max_tokens)
            t_gen_ms = (time.perf_counter() - t_resp0) * 1000.0
            # Close model turn in KV cache for multi-turn continuity
            eng.decode_text(f"{TURN_END}\n", add_special=False, parse_special=True)

            parsed = parse_duplex_output(gen_raw)
            silence_followup = None
            # When a continuous VOICE_SPEAKING span ends with ACT_LISTEN, emit EVT_SILENCE
            # (mirroring real VAD end-of-speech silence) without re-prefilling any audio.
            if probe_idx >= 0 and parsed["action"] == "listen":
                t_sil0 = time.perf_counter()
                eng.decode_text(
                    f"{TURN_START}user\n{Tokens.EVT_SILENCE}{TURN_END}\n{MODEL_THOUGHT_PREFIX}",
                    add_special=False,
                    parse_special=True,
                    compute_last_logits=True,
                )
                sil_ttft_ms = (time.perf_counter() - t_sil0) * 1000.0
                sil_ids, sil_raw = eng.generate_greedy(max_new_tokens=args.max_tokens)
                sil_total_ms = (time.perf_counter() - t_sil0) * 1000.0
                eng.decode_text(f"{TURN_END}\n", add_special=False, parse_special=True)
                silence_followup = {
                    "ttft_ms": round(sil_ttft_ms, 1),
                    "total_gen_ms": round(sil_total_ms, 1),
                    "n_gen_tokens": len(sil_ids),
                    "parsed": parse_duplex_output(sil_raw),
                }
                sfp = silence_followup["parsed"]
                print(
                    f"  [EVT_SILENCE FOLLOWUP] -> TOFU [{sfp['action']}]: {sfp['plain_text']!r} "
                    f"| thought={sfp['thought']!r} (ttft={sil_ttft_ms:.0f}ms)"
                )
                if sfp["tool_calls"]:
                    print(f"  [EVT_SILENCE TOOL_CALLS]: {sfp['tool_calls']}")
            print(f"[{item['id']}] USER ({item['duration_s']:.2f}s): {item['text']}")
            print(
                f"  -> TOFU [{parsed['action']}]: {parsed['plain_text']!r} "
                f"| thought={parsed['thought']!r}"
            )
            if parsed["tool_calls"]:
                print(f"  -> TOOL_CALLS: {parsed['tool_calls']}")
            print(
                f"  -> kv_pos={eng.cur_pos} | chunk_avg={np.mean(chunk_ms_list):.1f}ms | "
                f"end_to_first_logit={t_ttft_ms:.1f}ms | total_gen={t_gen_ms:.1f}ms ({len(gen_ids)} toks)"
            )
            print("-" * 72)

            results.append(
                {
                    "turn_id": item["id"],
                    "user_text": item["text"],
                    "duration_s": item["duration_s"],
                    "mid_probe": probe_info,
                    "response": parsed,
                    "silence_followup": silence_followup,
                    "chunk_avg_ms": round(float(np.mean(chunk_ms_list)), 1),
                    "end_to_first_logit_ms": round(t_ttft_ms, 1),
                    "total_gen_ms": round(t_gen_ms, 1),
                    "n_gen_tokens": len(gen_ids),
                    "kv_pos_after": eng.cur_pos,
                }
            )

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved conversation test results to {args.out}")


if __name__ == "__main__":
    main()
