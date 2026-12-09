"""Quick HF BF16 Gate 1 real-mic canary + ReazonSpeech held-out + duplex smoke eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

from tofu_llm.eval.real_mic_gate import char_error_rate, is_hallucination
from tofu_llm.protocol import ALL_PROTOCOL_TOKEN_IDS


def transcribe(model, processor, wav_path: str, instruction: str = "次の音声を日本語で正確に文字起こししてください。文字起こしのみを出力してください。") -> str:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "audio", "audio": audio},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=prompt, audio=[audio], sampling_rate=sr, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="google/gemma-4-12B-it")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--live-dir", default="data/eval/live_mic")
    ap.add_argument("--heldout", default="data/eval/reazon_heldout_v06.jsonl")
    ap.add_argument("--heldout-n", type=int, default=5)
    ap.add_argument("--out", default="outputs/gate1_v06_ep1_bf16.json")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model)
    base = AutoModelForMultimodalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    live_cases = [
        ("live_mic_064", f"{args.live_dir}/20261209-200206-022647_064.wav", "私の会話で聞こえますか?"),
        ("live_mic_068", f"{args.live_dir}/20261209-200206-022647_068.wav", "大丈夫ですか?どうされましたか?"),
        ("live_mic_070", f"{args.live_dir}/20261209-200206-022647_070.wav", "大丈夫ですか?どうしましたか?聞こえていますか?"),
    ]
    results = []
    for cid, wav, ref in live_cases:
        hyp = transcribe(model, processor, wav)
        cer = char_error_rate(ref, hyp)
        hal = is_hallucination(ref, hyp)
        print(f"[LIVE] {cid}: CER={cer:.4f} hal={hal} | ref={ref} | hyp={hyp}", flush=True)
        results.append({"id": cid, "group": "live_mic", "ref": ref, "hyp": hyp, "cer": cer, "hallucination": hal})

    heldout_path = Path(args.heldout)
    if heldout_path.exists():
        lines = heldout_path.read_text(encoding="utf-8").splitlines()[: args.heldout_n]
        for line in lines:
            row = json.loads(line)
            turn = row["turns"][0]
            ref = turn["assistant_text"]
            hyp = transcribe(model, processor, turn["audio_path"])
            cer = char_error_rate(ref, hyp)
            hal = is_hallucination(ref, hyp)
            print(f"[HELDOUT] {row['session_id']}: CER={cer:.4f} hal={hal} | ref={ref} | hyp={hyp}", flush=True)
            results.append({"id": row["session_id"], "group": "reazon_heldout", "ref": ref, "hyp": hyp, "cer": cer, "hallucination": hal})

    live_cers = [r["cer"] for r in results if r["group"] == "live_mic"]
    ho_cers = [r["cer"] for r in results if r["group"] == "reazon_heldout"]
    summary = {
        "adapter": args.adapter,
        "live_avg_cer": sum(live_cers) / max(len(live_cers), 1),
        "live_hallucinations": sum(1 for r in results if r["group"] == "live_mic" and r["hallucination"]),
        "heldout_avg_cer": sum(ho_cers) / max(len(ho_cers), 1) if ho_cers else None,
        "cases": results,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "cases"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
