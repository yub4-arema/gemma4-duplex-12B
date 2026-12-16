"""Prepare strictly disjoint ReazonSpeech held-out eval + Gate 2 pool for v0.7."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re

import numpy as np

from tofu_llm.schema import ReplaySession, ReplayTurn

DATASET_ID = "japanese-asr/ja_asr.reazonspeech_test"
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")

ASR_INSTRUCTIONS = [
    "以下の音声を日本語でそのまま正確に書き起こしてください。書き起こしのみ出力してください。",
    "この音声を一字一句そのまま文字起こししてください。",
    "聞こえた日本語をそのまま文字起こししてください。",
    "音声を聞き取って、正確にテキスト化してください。",
    "今の音声で話している内容をそのまま文字にしてください。",
]
ASR_SYSTEM_PROMPT = (
    "あなたは正確な日本語文字起こしを行うアシスタントです。"
    "余計な前置きや記号を付けず、聞こえた内容だけを返してください。"
)


def _is_clean_transcript(text: str) -> bool:
    t = text.strip()
    if not (6 <= len(t) <= 60):
        return False
    if any(bad in t for bad in ("http", "<", ">", "unused", "[", "]", "{", "}")):
        return False
    return bool(JA_CHAR_RE.search(t))


def _resample_linear(arr: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr:
        return arr.astype(np.float32, copy=False)
    n_out = max(1, int(round(len(arr) * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _write_wav16k(path: Path, samples: np.ndarray) -> float:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm16.tobytes())
    return len(pcm16) / 16000.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build v0.7 held-out ASR & Gate 2 ReazonSpeech pools.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--heldout-count", type=int, default=50)
    parser.add_argument("--gate2-count", type=int, default=50)
    args = parser.parse_args()

    from datasets import Audio, load_dataset
    import soundfile as sf

    root = args.project_root.resolve()
    ho_dir = root / "data/eval/audio_reazon_v07/heldout"
    g2_dir = root / "data/eval/audio_reazon_v07/gate2_pool"
    ho_dir.mkdir(parents=True, exist_ok=True)
    g2_dir.mkdir(parents=True, exist_ok=True)

    target_total = args.heldout_count + args.gate2_count
    ds = load_dataset(DATASET_ID, split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    collected: list[dict[str, object]] = []
    seen_texts: set[str] = set()
    max_raw_idx = -1

    for raw_idx, row in enumerate(ds):
        max_raw_idx = raw_idx
        text = str(row.get("transcription") or "").strip()
        if text in seen_texts or not _is_clean_transcript(text):
            continue
        audio = row.get("audio")
        if not isinstance(audio, dict) or not audio.get("bytes"):
            continue
        try:
            arr, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
        except Exception:
            continue
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        wav16 = _resample_linear(arr, int(sr), 16000)
        dur = len(wav16) / 16000.0
        if not (1.2 <= dur <= 12.0):
            continue
        rms = float(np.sqrt(np.mean(wav16 * wav16) + 1e-12))
        if rms < 0.005:
            continue

        seen_texts.add(text)
        collected.append(
            {
                "dataset_index": raw_idx,
                "text": text,
                "duration_s": round(dur, 3),
                "rms": round(rms, 5),
                "wav16": wav16,
            }
        )
        if len(collected) >= target_total:
            break

    if len(collected) < target_total:
        raise RuntimeError(f"Only collected {len(collected)} clean clips, needed {target_total}")

    ho_sessions: list[str] = []
    for i, item in enumerate(collected[: args.heldout_count]):
        rel = f"data/eval/audio_reazon_v07/heldout/reazon_ho_{i:03d}.wav"
        _write_wav16k(root / rel, item["wav16"])  # type: ignore[arg-type]
        rep = ReplaySession(
            session_id=f"reazon_v07_ho_{i:03d}",
            task_type="asr",
            system_prompt=ASR_SYSTEM_PROMPT,
            turns=[
                ReplayTurn(
                    user_text=ASR_INSTRUCTIONS[i % len(ASR_INSTRUCTIONS)],
                    audio_path=rel,
                    assistant_text=str(item["text"]),
                )
            ],
        )
        ho_sessions.append(rep.model_dump_json())

    ho_jsonl = root / "data/eval/reazon_heldout_v07.jsonl"
    ho_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ho_jsonl.write_text("\n".join(ho_sessions) + "\n", encoding="utf-8")

    g2_rows: list[str] = []
    for j, item in enumerate(collected[args.heldout_count : target_total]):
        rel = f"data/eval/audio_reazon_v07/gate2_pool/reazon_g2_{j:03d}.wav"
        _write_wav16k(root / rel, item["wav16"])  # type: ignore[arg-type]
        g2_rows.append(
            json.dumps(
                {
                    "id": f"reazon_v07_g2_{j:03d}",
                    "audio_path": rel,
                    "text": str(item["text"]),
                    "duration_s": item["duration_s"],
                    "dataset_index": item["dataset_index"],
                },
                ensure_ascii=False,
            )
        )

    g2_jsonl = root / "data/eval/reazon_gate2_pool.jsonl"
    g2_jsonl.write_text("\n".join(g2_rows) + "\n", encoding="utf-8")

    reserved_path = root / "data/eval/reazon_v07_reserved_indices.json"
    reserved_payload = {
        "dataset_id": DATASET_ID,
        "max_reserved_idx": max_raw_idx,
        "reserved_indices": [int(c["dataset_index"]) for c in collected],  # type: ignore[arg-type]
        "reserved_texts": sorted(seen_texts),
    }
    reserved_path.write_text(json.dumps(reserved_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "heldout_count": len(ho_sessions),
                "gate2_pool_count": len(g2_rows),
                "max_reserved_idx": max_raw_idx,
                "heldout_jsonl": str(ho_jsonl.relative_to(root).as_posix()),
                "gate2_pool_jsonl": str(g2_jsonl.relative_to(root).as_posix()),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
