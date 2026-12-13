"""Clean-room PEFT merge, verification, BF16 GGUF conversion, token_type patch, imatrix & Q4_0/Q4_K_M quantization (`v09`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

_V09_ROOT = Path(__file__).resolve().parents[1]
_V09_SRC = _V09_ROOT / "src"
if str(_V09_SRC) not in sys.path:
    sys.path.insert(0, str(_V09_SRC))

from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, EVT_LISTENING, EVT_PLAYING  # noqa: E402

CONTROL_TOKEN_IDS: tuple[int, ...] = (ACT_IDLE, EVT_LISTENING, EVT_PLAYING, ACT_SPEAK, ACT_LISTEN, ACT_YIELD)
UNTOUCHED_CHECK_IDS: tuple[int, ...] = (2, 100, 105, 1000, 5000)
PATCH_UNUSED_IDS: range = range(6, 18)  # <unused0> .. <unused11> -> GGUF USER_DEFINED (4)
USER_DEFINED_TOKEN_TYPE = 4

_FALLBACK_CALIB_SAMPLES: tuple[str, ...] = (
    "おはようございます！今日も配信を見に来てくれてありがとうございます。みんな元気にしてたかな？",
    "[motion:smile][soft breathy] あっ、その話題すごく気になる！大学の研究室でもこの前ちょうど同じ議論をしてたんだよ。",
    "[motion:think] えっとね、まずは要件を三つに整理してみようか。一つ目は推論速度、二つ目は音声認識の精度、三つ目は配信画面との同期だよ。",
    "[motion:suprised] ええっ、そんなに早く終わったの！？[giggle] すごいなあ、トウフも負けてられないな！",
    "[motion:nod] うんうん、わかるよ。最初の一歩が一番大変だよね。でもコツコツ続ければ絶対に形になると思うんだ。",
    "[skip]",
    "[motion:angry] もうっ、徹夜でレポート書いたのに保存し忘れるとかありえないよ〜！……って、一応バックアップ残ってた！セーフ！",
    "[motion:funny][lighthearted chuckle] ご学友のみんな、今日の晩ごはん何食べた？トウフはさっきコンビニの新作プリンを見つけてテンション上がってるところ！",
)


def merge_and_verify_adapter(
    base_model: str,
    adapter_dir: Path,
    merged_dir: Path,
) -> dict[str, object]:
    """Merge LoRA + `trainable_tokens_delta` into BF16 base weights and assert integrity."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForConditionalGeneration

    print(f"[1/6] Loading base model {base_model} on CPU...", flush=True)
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    emb_w_before = model.get_input_embeddings().weight.detach().float()
    hi = min(10000, int(emb_w_before.shape[0]))
    lo = min(1000, hi - 1)
    med_norm = float(emb_w_before[lo:hi].norm(dim=-1).median().item())
    orig_ctrl = {tid: emb_w_before[tid].clone() for tid in CONTROL_TOKEN_IDS}
    orig_untouched = {tid: emb_w_before[tid].clone() for tid in UNTOUCHED_CHECK_IDS}

    print(f"[2/6] Loading PEFT adapter from {adapter_dir} and merging...", flush=True)
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    emb_ptr = merged.get_input_embeddings().weight.data_ptr()
    head_ptr = merged.lm_head.weight.data_ptr()
    if emb_ptr != head_ptr:
        raise RuntimeError(f"Tied weight broken after merge: embed ptr {emb_ptr} != lm_head ptr {head_ptr}")

    emb_w_after = merged.get_input_embeddings().weight.detach().float()
    if not torch.isfinite(emb_w_after).all():
        raise RuntimeError("Non-finite weights in merged embed_tokens")

    ctrl_deltas: dict[int, dict[str, float]] = {}
    for tid in CONTROL_TOKEN_IDS:
        max_delta = float((emb_w_after[tid] - orig_ctrl[tid]).abs().max().item())
        row_norm = float(emb_w_after[tid].norm().item())
        ctrl_deltas[tid] = {"max_abs_delta": round(max_delta, 6), "norm": round(row_norm, 4)}
        if max_delta <= 0.01:
            raise RuntimeError(f"Control token ID {tid} barely changed after merge (delta={max_delta} <= 0.01)")
        if row_norm >= 10.0 * med_norm:
            raise RuntimeError(f"Control token ID {tid} norm exploded ({row_norm} >= 10x median {med_norm})")

    for tid in UNTOUCHED_CHECK_IDS:
        diff = float((emb_w_after[tid] - orig_untouched[tid]).abs().max().item())
        if diff > 1e-6:
            raise RuntimeError(f"Untouched token row {tid} was modified during training/merge (diff={diff})")

    print(f"[3/6] Verified tied embed/lm_head & control deltas: {ctrl_deltas}", flush=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    proc_src = str(adapter_dir) if (adapter_dir / "tokenizer.json").exists() else base_model
    AutoProcessor.from_pretrained(proc_src, local_files_only=True).save_pretrained(str(merged_dir))
    return {"med_norm": med_norm, "ctrl_deltas": ctrl_deltas, "merged_dir": str(merged_dir)}


def patch_gguf_token_types(gguf_path: Path, llama_cpp_dir: Path, token_ids: range = PATCH_UNUSED_IDS) -> None:
    """Patch `tokenizer.ggml.token_type` for `<unused0..11>` to `4 (USER_DEFINED)` and verify."""
    gguf_py = str(llama_cpp_dir / "gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(1, gguf_py)
    import gguf  # type: ignore

    reader = gguf.GGUFReader(str(gguf_path), "r+")
    field = reader.get_field("tokenizer.ggml.token_type")
    if field is None:
        raise RuntimeError(f"Missing tokenizer.ggml.token_type in {gguf_path}")
    for tid in token_ids:
        arr = field.parts[field.data[tid]]
        arr[0] = np.int32(USER_DEFINED_TOKEN_TYPE)
    del reader

    # Re-open read-only and verify persistence on disk.
    verify_reader = gguf.GGUFReader(str(gguf_path), "r")
    vfield = verify_reader.get_field("tokenizer.ggml.token_type")
    bad = {tid: int(vfield.parts[vfield.data[tid]][0]) for tid in token_ids if int(vfield.parts[vfield.data[tid]][0]) != USER_DEFINED_TOKEN_TYPE}
    if bad:
        raise RuntimeError(f"Failed to persist USER_DEFINED token_type patch in {gguf_path}: {bad}")
    print(f"Verified GGUF token_type={USER_DEFINED_TOKEN_TYPE} for IDs {token_ids.start}..{token_ids.stop - 1} in {gguf_path.name}", flush=True)


def build_calibration_file(val_jsonl: Path | None, calib_txt: Path, min_bytes: int = 80_000) -> int:
    """Create non-empty Japanese conversation + Tofulive tag calibration text for `llama-imatrix`."""
    lines: list[str] = []
    if val_jsonl is not None and val_jsonl.exists():
        for raw in val_jsonl.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            rec = json.loads(raw)
            sys_txt = (rec.get("system_text") or "").strip()
            parts: list[str] = []
            if sys_txt and len(parts) == 0 and len(lines) % 10 == 0:
                parts.append(sys_txt)
            for h in rec.get("history") or []:
                if h.get("user_text"):
                    parts.append(f"User: {h['user_text']}")
                if h.get("ai_text"):
                    parts.append(f"Tofu: {h['ai_text']}")
            u = rec.get("heard_text") or rec.get("text_input") or ""
            if u and not u.startswith("["):
                parts.append(f"User: {u}")
            resp = (rec.get("response_text") or "").strip()
            if resp:
                parts.append(f"Tofu: {resp}")
            if parts:
                lines.append("\n".join(parts))

    lines.extend(_FALLBACK_CALIB_SAMPLES * 8)
    text = "\n\n".join(lines).strip()
    while len(text.encode("utf-8")) < min_bytes:
        text = text + "\n\n" + "\n\n".join(_FALLBACK_CALIB_SAMPLES * 8)
    calib_txt.parent.mkdir(parents=True, exist_ok=True)
    calib_txt.write_text(text + "\n", encoding="utf-8")
    n_bytes = len(text.encode("utf-8"))
    print(f"Built calibration text {calib_txt} ({n_bytes:,} bytes)", flush=True)
    return n_bytes


def _resolve_llama_bin(llama_cpp_dir: Path, name: str) -> Path:
    """Resolve a `llama.cpp` binary across Linux (`build/bin/<name>`) and Windows (`.exe`)."""
    candidates = [
        llama_cpp_dir / "build" / "bin" / name,
        llama_cpp_dir / "build" / "bin" / f"{name}.exe",
        llama_cpp_dir / name,
        llama_cpp_dir / f"{name}.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge PEFT adapter, convert/patch GGUF, build imatrix, quantize Q4_0 & Q4_K_M")
    p.add_argument("--base-model", default="google/gemma-4-12B-it")
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stem", default="gemma4-12b-duplex-v09")
    p.add_argument("--llama-cpp-dir", type=Path, default=Path("/data/t2511162/llama.cpp"))
    p.add_argument("--val-jsonl", type=Path, default=_V09_ROOT / "data" / "duplex_v1" / "val.jsonl")
    p.add_argument("--n-gpu-layers", type=int, default=99)
    p.add_argument("--split-mode", choices=("none", "layer", "row", "tensor"), default="layer")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--chunks", type=int, default=80)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = args.out_dir / f"{args.stem}-merged-bf16-hf"
    bf16_gguf = args.out_dir / f"{args.stem}-bf16.gguf"
    calib_txt = args.out_dir / f"{args.stem}-calib.txt"
    imatrix_gguf = args.out_dir / f"{args.stem}-imatrix.gguf"
    q4_0_gguf = args.out_dir / f"{args.stem}-q4_0.gguf"
    q4_km_gguf = args.out_dir / f"{args.stem}-q4_k_m.gguf"

    merge_stats = merge_and_verify_adapter(args.base_model, args.adapter_dir, merged_dir)

    print("[4/6] Converting merged HF model to BF16 GGUF...", flush=True)
    convert_py = args.llama_cpp_dir / "convert_hf_to_gguf.py"
    _run_cmd([sys.executable, str(convert_py), str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"])
    patch_gguf_token_types(bf16_gguf, args.llama_cpp_dir)

    print("[5/6] Building imatrix calibration...", flush=True)
    build_calibration_file(args.val_jsonl, calib_txt)
    llama_imatrix = _resolve_llama_bin(args.llama_cpp_dir, "llama-imatrix")
    imatrix_cmd = [
        str(llama_imatrix),
        "-m",
        str(bf16_gguf),
        "-f",
        str(calib_txt),
        "-o",
        str(imatrix_gguf),
        "-ngl",
        str(args.n_gpu_layers),
        "-sm",
        str(args.split_mode),
        "-c",
        "512",
        "--chunks",
        str(args.chunks),
        "-t",
        str(args.threads),
    ]
    _run_cmd(imatrix_cmd)

    print("[6/6] Quantizing Q4_0 and Q4_K_M with F16 token embeddings & imatrix...", flush=True)
    llama_quantize = _resolve_llama_bin(args.llama_cpp_dir, "llama-quantize")
    for qtype, out_gguf in (("Q4_0", q4_0_gguf), ("Q4_K_M", q4_km_gguf)):
        _run_cmd(
            [
                str(llama_quantize),
                "--token-embedding-type",
                "f16",
                "--imatrix",
                str(imatrix_gguf),
                str(bf16_gguf),
                str(out_gguf),
                qtype,
                str(args.threads),
            ]
        )
        patch_gguf_token_types(out_gguf, args.llama_cpp_dir)

    report = {
        **merge_stats,
        "bf16_gguf": str(bf16_gguf),
        "imatrix_gguf": str(imatrix_gguf),
        "q4_0_gguf": str(q4_0_gguf),
        "q4_k_m_gguf": str(q4_km_gguf),
    }
    (args.out_dir / "merge_quantize_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"DONE: {q4_0_gguf.name} & {q4_km_gguf.name} ready.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
