"""Fetch real Japanese human speech clips from ungated ReazonSpeech test split for non-Duplex replay & held-out ASR eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import wave

import httpx

from tofu_llm.schema import ReplaySession, ReplayTurn

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET_ID = "japanese-asr/ja_asr.reazonspeech_test"
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")

ASR_INSTRUCTIONS = [
    "この音声を一字一句そのまま文字起こししてください。",
    "この音声の内容をそのまま書き起こしてください。",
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
    if not (6 <= len(t) <= 55):
        return False
    if any(bad in t for bad in ("http", "<", ">", "unused", "[", "]")):
        return False
    return bool(JA_CHAR_RE.search(t))


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        frames = w.getnframes()
        if sr != 16000 or ch != 1 or sw != 2:
            raise ValueError(f"Unexpected WAV format in {path}: sr={sr}, ch={ch}, sw={sw}")
        return frames / float(sr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 65 ReazonSpeech clips and build replay/held-out JSONLs.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--target-clips", type=int, default=65)
    args = parser.parse_args()

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    root = args.project_root.resolve()
    audio_dir = root / "data/audio/reazon"
    audio_dir.mkdir(parents=True, exist_ok=True)

    offsets = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
    collected: list[dict[str, str | int]] = []
    seen_texts: set[str] = set()

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for offset in offsets:
            if len(collected) >= args.target_clips:
                break
            resp = client.get(
                HF_ROWS_URL,
                params={
                    "dataset": DATASET_ID,
                    "config": "default",
                    "split": "test",
                    "offset": offset,
                    "length": 50,
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            for item in rows:
                if len(collected) >= args.target_clips:
                    break
                row = item.get("row", {})
                text = str(row.get("transcription") or "").strip()
                if text in seen_texts or not _is_clean_transcript(text):
                    continue
                audio_list = row.get("audio") or []
                if not audio_list or not audio_list[0].get("src"):
                    continue
                audio_url = audio_list[0]["src"]
                idx = len(collected)
                wav_rel = f"data/audio/reazon/reazon_{idx:03d}.wav"
                wav_path = root / wav_rel

                if not wav_path.exists():
                    aresp = client.get(audio_url)
                    if aresp.status_code != 200 or len(aresp.content) < 500:
                        continue
                    with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tf:
                        tf.write(aresp.content)
                        tmp_flac = Path(tf.name)
                    try:
                        subprocess.run(
                            [
                                ffmpeg_bin,
                                "-y",
                                "-loglevel",
                                "error",
                                "-i",
                                str(tmp_flac),
                                "-ar",
                                "16000",
                                "-ac",
                                "1",
                                "-c:a",
                                "pcm_s16le",
                                str(wav_path),
                            ],
                            check=True,
                        )
                    except subprocess.CalledProcessError:
                        wav_path.unlink(missing_ok=True)
                        continue
                    finally:
                        tmp_flac.unlink(missing_ok=True)

                try:
                    dur = _wav_duration(wav_path)
                except Exception:
                    wav_path.unlink(missing_ok=True)
                    continue
                if not (1.2 <= dur <= 10.0) or wav_path.stat().st_size <= 1000:
                    wav_path.unlink(missing_ok=True)
                    continue

                seen_texts.add(text)
                collected.append(
                    {
                        "idx": idx,
                        "audio_path": wav_rel,
                        "transcription": text,
                        "duration_s": round(dur, 2),
                    }
                )

    if len(collected) < args.target_clips:
        raise RuntimeError(f"Only collected {len(collected)}/{args.target_clips} valid ReazonSpeech clips")

    # Clips 0..4 -> 5 held-out ASR eval sessions
    heldout_path = root / "data/eval/reazon_heldout.jsonl"
    heldout_path.parent.mkdir(parents=True, exist_ok=True)
    with heldout_path.open("w", encoding="utf-8") as fh:
        for i in range(5):
            clip = collected[i]
            sess = ReplaySession(
                session_id=f"reazon-heldout-{i:02d}",
                task_type="asr",
                system_prompt=None,
                turns=[
                    ReplayTurn(
                        user_text=ASR_INSTRUCTIONS[0],
                        audio_path=str(clip["audio_path"]),
                        assistant_text=str(clip["transcription"]),
                        thought="",
                    )
                ],
            )
            fh.write(sess.model_dump_json() + "\n")

    # Clips 5..44 -> 30 ASR replay sessions (20 x 1-turn using clips 5..24, 10 x 2-turn using clips 25..44)
    asr_replay_path = root / "data/raw/reazon_asr_replay.jsonl"
    asr_replay_path.parent.mkdir(parents=True, exist_ok=True)
    asr_sessions: list[ReplaySession] = []
    for k in range(20):
        clip = collected[5 + k]
        asr_sessions.append(
            ReplaySession(
                session_id=f"reazon-asr-{k:02d}",
                task_type="asr",
                system_prompt=None if k % 2 == 0 else ASR_SYSTEM_PROMPT,
                turns=[
                    ReplayTurn(
                        user_text=ASR_INSTRUCTIONS[k % len(ASR_INSTRUCTIONS)],
                        audio_path=str(clip["audio_path"]),
                        assistant_text=str(clip["transcription"]),
                        thought="",
                    )
                ],
            )
        )
    for k in range(10):
        c1 = collected[25 + 2 * k]
        c2 = collected[25 + 2 * k + 1]
        asr_sessions.append(
            ReplaySession(
                session_id=f"reazon-asr-{20 + k:02d}",
                task_type="asr",
                system_prompt=None if k % 2 == 0 else ASR_SYSTEM_PROMPT,
                turns=[
                    ReplayTurn(
                        user_text=ASR_INSTRUCTIONS[(2 * k) % len(ASR_INSTRUCTIONS)],
                        audio_path=str(c1["audio_path"]),
                        assistant_text=str(c1["transcription"]),
                        thought="",
                    ),
                    ReplayTurn(
                        user_text=ASR_INSTRUCTIONS[(2 * k + 1) % len(ASR_INSTRUCTIONS)],
                        audio_path=str(c2["audio_path"]),
                        assistant_text=str(c2["transcription"]),
                        thought="",
                    ),
                ],
            )
        )
    with asr_replay_path.open("w", encoding="utf-8") as fh:
        for sess in asr_sessions:
            fh.write(sess.model_dump_json() + "\n")

    # Clips 45..64 -> 20 candidates for Claude natural Audio-IN QA/summary ReplaySessions
    qa_candidates_path = root / "data/raw/reazon_qa_candidates.json"
    qa_candidates = [
        {
            "idx": c["idx"],
            "audio_path": c["audio_path"],
            "transcription": c["transcription"],
        }
        for c in collected[45:65]
    ]
    qa_candidates_path.write_text(json.dumps(qa_candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved {len(collected)} ReazonSpeech WAVs under {audio_dir}")
    print(f"  Held-out eval: {heldout_path} (5 sessions)")
    print(f"  ASR replay:    {asr_replay_path} ({len(asr_sessions)} sessions)")
    print(f"  QA candidates: {qa_candidates_path} ({len(qa_candidates)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
