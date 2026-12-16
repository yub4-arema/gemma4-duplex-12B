"""Merge Duplex v2 PEFT LoRA + trainable protocol token embeddings into Gemma 4 12B and print GGUF steps."""

from __future__ import annotations

import argparse
from pathlib import Path

from tofu_llm.protocol import ALL_PROTOCOL_TOKEN_IDS, ALL_PROTOCOL_TOKENS
from tofu_llm.train.train_lora import register_protocol_tokens, resolve_gemma4_model_class


def _verify_merged_protocol_tokens(merged: object, adapter_dir: Path, tokenizer: object) -> None:
    """Verify trained protocol token rows and atomic tokenization survived merging."""
    import torch
    from safetensors import safe_open

    actual_ids = list(tokenizer.encode("".join(ALL_PROTOCOL_TOKENS), add_special_tokens=False))
    if actual_ids != ALL_PROTOCOL_TOKEN_IDS:
        raise RuntimeError(f"Merged tokenizer split protocol tokens: {actual_ids}")

    in_emb = merged.get_input_embeddings().weight
    out_emb_mod = merged.get_output_embeddings()
    out_emb = out_emb_mod.weight if out_emb_mod is not None else None

    adapter_file = adapter_dir / "adapter_model.safetensors"
    if adapter_file.exists():
        with safe_open(str(adapter_file), framework="pt") as sf:
            tok_keys = [k for k in sf.keys() if "trainable_tokens_delta" in k]
            if tok_keys:
                trained = sf.get_tensor(tok_keys[0]).float()
                idx = torch.tensor(ALL_PROTOCOL_TOKEN_IDS, dtype=torch.long, device=in_emb.device)
                merged_in = in_emb[idx].detach().float().cpu()
                diff = float((merged_in - trained).abs().max().item())
                print(f"Verified input_embeddings[6:18] vs trained delta: max_abs_diff={diff:.6f}")
                if diff > 0.05:
                    raise RuntimeError(f"Merged input embeddings diverged from trained tokens: max_diff={diff}")

    if out_emb is not None and out_emb.data_ptr() != in_emb.data_ptr():
        with torch.no_grad():
            idx_in = torch.tensor(ALL_PROTOCOL_TOKEN_IDS, dtype=torch.long, device=in_emb.device)
            idx_out = torch.tensor(ALL_PROTOCOL_TOKEN_IDS, dtype=torch.long, device=out_emb.device)
            out_diff = float((out_emb[idx_out].float() - in_emb[idx_in].float().to(out_emb.device)).abs().max().item())
            if out_diff > 0.05:
                out_emb[idx_out] = in_emb[idx_in].to(dtype=out_emb.dtype, device=out_emb.device)
                print(f"Copied input_embeddings[6:18] -> untied lm_head (diff was {out_diff:.6f})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Duplex v2 PEFT adapter into base model.")
    parser.add_argument("--base-model", default="google/gemma-4-12B-it")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--llama-cpp-dir", type=Path, default=None, help="Optional llama.cpp repo path")
    parser.add_argument("--quant", default="Q4_K_M", help="Target GGUF quant (e.g. Q4_K_M or Q4_0)")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    ModelClass = resolve_gemma4_model_class()
    print(f"Loading base model ({ModelClass.__name__}): {args.base_model}")
    base = ModelClass.from_pretrained(args.base_model, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(args.adapter_dir)
    tokenizer = getattr(processor, "tokenizer", processor)
    register_protocol_tokens(tokenizer)

    print(f"Loading PEFT adapter (including trainable_token_indices): {args.adapter_dir}")
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = model.merge_and_unload()
    _verify_merged_protocol_tokens(merged, args.adapter_dir, tokenizer)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    processor.save_pretrained(args.out_dir)
    print(f"Merged HF model + processor saved to: {args.out_dir}")

    f16_gguf = args.out_dir.parent / f"{args.out_dir.name}-bf16.gguf"
    quant_gguf = args.out_dir.parent / f"{args.out_dir.name}-{args.quant}.gguf"
    conv_script = (
        str(args.llama_cpp_dir / "convert_hf_to_gguf.py")
        if args.llama_cpp_dir
        else "<llama.cpp>/convert_hf_to_gguf.py"
    )
    print("\nNext steps to create GGUF for Windows llama-server (preserving 12 trained embeddings):")
    print(f"  1) python {conv_script} {args.out_dir} --outfile {f16_gguf} --outtype bf16")
    print(
        f"  2) (Optional imatrix) llama-imatrix -m {f16_gguf} -f <calib_text.txt> -o {args.out_dir.parent}/imatrix.dat"
    )
    print(
        f"  3) llama-quantize --token-embedding-type f16 [--imatrix {args.out_dir.parent}/imatrix.dat] "
        f"{f16_gguf} {quant_gguf} {args.quant}"
    )
    print(
        f"  4) Run with mmproj: llama-server -m {quant_gguf} --mmproj mmproj-gemma-4-12B-it-BF16.gguf -ngl 99 -fa on"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
