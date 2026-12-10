"""Generate diverse persona-matched Japanese replies using Base google/gemma-4-12B-it across idle GPUs.

Shards input transcript prompts across `--world-size` workers (`--rank`). Each worker runs
pure text BF16 inference with Base Gemma 4 so replies match each persona naturally without
handwritten template phrases or cross-persona leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

FORBIDDEN_NON_TOFU_TERMS = ("トウフ", "豆腐", "ご学友", "履修", "単位", "サーバーの隣")
BAD_OUTPUT_SUBSTRINGS = ("<unused", "<|turn", "<turn|>", "<|channel", "<channel|>", "http", "```")
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _clean_reply(text: str, persona_id: str) -> str | None:
    cleaned = text.strip()
    if "<channel|>" in cleaned:
        cleaned = cleaned.split("<channel|>", 1)[-1].strip()
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    # Remove enclosing quotes if the model wrapped its whole reply
    if len(cleaned) >= 2 and cleaned[0] in ("「", '"') and cleaned[-1] in ("」", '"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned or len(cleaned) < 4 or len(cleaned) > 130:
        return None
    if not JA_CHAR_RE.search(cleaned):
        return None
    if any(b in cleaned for b in BAD_OUTPUT_SUBSTRINGS):
        return None
    if persona_id != "tofu" and any(term in cleaned for term in FORBIDDEN_NON_TOFU_TERMS):
        return None
    # Keep concise (max 2 sentences for crisp duplex pacing)
    parts = [p for p in re.split(r"(?<=[。！？!?])", cleaned) if p.strip()]
    if len(parts) > 2:
        cleaned = "".join(parts[:2]).strip()
    return cleaned if 4 <= len(cleaned) <= 120 else None


def _fallback_reply(persona_id: str) -> str:
    if persona_id in {"general_polite_adult", "general_job_interviewee", "calm_formal_assistant"}:
        return "はい、承知いたしました。もう少し詳しくお聞かせいただけますか。"
    if persona_id == "casual_everyday_friend":
        return "あー、なるほどね！それで、そのあとどうなったの？"
    if persona_id == "kansai_buddy":
        return "へえ、そうなんや！もうちょい詳しく聞かせてや。"
    return "なるほど、そうですね。もう少し詳しく教えてください。"


def main() -> int:
    parser = argparse.ArgumentParser(description="Sharded Base Gemma 4 12B BF16 reply generator.")
    parser.add_argument("--prompts-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--base-model", default="google/gemma-4-12B-it")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for gen_v07_replies_worker")
    if torch.cuda.device_count() > 1:
        if float(torch.ones(64, device="cuda:0").to("cuda:1").sum().item()) != 64.0:
            raise RuntimeError(
                "Broken GPU P2P between visible GPUs; pick a cross-NUMA pair such as 0,5 / 1,6 / 2,7 / 3,8 / 4,9"
            )

    rows = [
        json.loads(line)
        for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    my_rows = [r for i, r in enumerate(rows) if (i % args.world_size) == args.rank]
    print(f"[rank {args.rank}/{args.world_size}] loaded {len(my_rows)} prompts", flush=True)

    processor = AutoProcessor.from_pretrained(args.base_model)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForMultimodalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    turn_end_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = [turn_end_id]
    if isinstance(tokenizer.eos_token_id, int) and tokenizer.eos_token_id not in eos_ids:
        eos_ids.append(tokenizer.eos_token_id)

    results: list[dict[str, object]] = []
    bs = max(1, int(args.batch_size))
    for start in range(0, len(my_rows), bs):
        batch = my_rows[start : start + bs]
        prompts: list[str] = []
        for row in batch:
            sys_prompt = (
                f"{row['persona_prompt']}\n"
                "音声会話の返答として、日本語で1〜2文（15〜65文字程度）で自然に短く答えてください。"
                "記号・箇条書き・メタ解説は使わず、話し言葉だけを出力してください。"
            )
            text = (
                f"<bos><|turn>system\n{sys_prompt}<turn|>\n"
                f"<|turn>user\n相手の発言: 「{row['transcript']}」<turn|>\n"
                f"<|turn>model\n<|channel>thought\n<channel|>"
            )
            prompts.append(text)

        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        in_len = int(enc["input_ids"].shape[1])

        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )

        for idx, row in enumerate(batch):
            raw = tokenizer.decode(out[idx, in_len:].tolist(), skip_special_tokens=False)
            if "<turn|>" in raw:
                raw = raw.split("<turn|>", 1)[0]
            if tokenizer.eos_token and raw.endswith(tokenizer.eos_token):
                raw = raw[: -len(tokenizer.eos_token)]
            reply = _clean_reply(raw, str(row["persona_id"]))
            used_fallback = reply is None
            if reply is None:
                reply = _fallback_reply(str(row["persona_id"]))
            results.append(
                {
                    **row,
                    "reply": reply,
                    "used_fallback": used_fallback,
                }
            )
        print(
            f"[rank {args.rank}] generated {min(start + bs, len(my_rows))}/{len(my_rows)}",
            flush=True,
        )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for item in results:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    fb = sum(1 for r in results if r["used_fallback"])
    print(f"[rank {args.rank}] wrote {len(results)} replies (fallback={fb}) -> {args.out_jsonl}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
