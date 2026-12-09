"""Build Duplex v0.6 training & held-out real-speech datasets (~41% real human speech).

Fetches real Japanese human speech clips from `japanese-asr/ja_asr.reazonspeech_test`
using Hugging Face `datasets` (fast parquet/arrow download), converts to 16kHz mono PCM WAV,
and builds:
  1. `data/eval/reazon_heldout_v06.jsonl` (50 held-out real-human ASR eval sessions)
  2. `data/raw/reazon_v06_asr_replay.jsonl` (400 real-human ASR ReplaySessions, 1- & 2-turn)
  3. `data/raw/reazon_v06_duplex_replay.jsonl` (150 real-human StreamSessions with continuous
     partial-prefix ACT_LISTEN + full-clip ACT_SPEAK turns so duplex actions generalize to real voices)
  4. `data/processed/train_v06.jsonl` (shuffled merge of train_v05 + new real-speech replay)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import wave

import numpy as np

from tofu_llm.data.personas import TRAIN_PERSONAS
from tofu_llm.schema import (
    ModelAction,
    OutputSegment,
    ReplaySession,
    ReplayTurn,
    StreamEvent,
    StreamSession,
    StreamTurn,
    VoiceInput,
)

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

REAL_DUPLEX_REACTIONS = [
    "うんうん、「{text}」ってことだね！ちゃんと聞こえてるよ。",
    "なるほどね、「{text}」かー！それでそれで？",
    "へえ、「{text}」なんだ！もう少し詳しく教えてよ。",
    "あー、「{text}」の話ね！わかる気がする。",
    "おお、「{text}」って聞こえたよ！続きも気になるな。",
]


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
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm16.tobytes())
    return len(pcm16) / 16000.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Duplex v0.6 dataset with ~41% real human speech.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--target-clips", type=int, default=650)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import Audio, load_dataset
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    root = args.project_root.resolve()
    audio_dir = root / "data/audio/reazon_v06"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATASET_ID} (streaming=True, decode=False)...")
    ds = load_dataset(DATASET_ID, split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    collected: list[dict[str, object]] = []
    seen_texts: set[str] = set()
    for row in ds:
        if len(collected) >= args.target_clips:
            break
        text = str(row.get("transcription") or "").strip()
        if text in seen_texts or not _is_clean_transcript(text):
            continue
        audio = row.get("audio")
        if not isinstance(audio, dict) or not audio.get("bytes"):
            continue
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "pipe:1",
            ],
            input=audio["bytes"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0 or len(proc.stdout) < 3200:
            continue
        wav16 = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
        dur = len(wav16) / 16000.0
        if not (1.2 <= dur <= 12.0):
            continue
        rms = float(np.sqrt(np.mean(wav16 * wav16) + 1e-12))
        if rms < 0.005:
            continue

        idx = len(collected)
        wav_rel = f"data/audio/reazon_v06/reazon_{idx:04d}.wav"
        wav_path = root / wav_rel
        if not wav_path.exists():
            _write_wav16k(wav_path, wav16)

        prefix_rel: str | None = None
        if dur >= 2.4:
            cut = int(len(wav16) * 0.55)
            prefix_rel = f"data/audio/reazon_v06/reazon_{idx:04d}_prefix.wav"
            prefix_path = root / prefix_rel
            if not prefix_path.exists():
                _write_wav16k(prefix_path, wav16[:cut])

        seen_texts.add(text)
        collected.append(
            {
                "idx": idx,
                "audio_path": wav_rel,
                "prefix_path": prefix_rel,
                "transcription": text,
                "duration_s": round(dur, 2),
            }
        )
        if len(collected) % 100 == 0:
            print(f"  collected {len(collected)}/{args.target_clips} clips...")

    if len(collected) < 600:
        raise RuntimeError(f"Only collected {len(collected)} valid clips (need >=600)")

    # 1) 50 held-out clips -> Gate 1 eval
    heldout_path = root / "data/eval/reazon_heldout_v06.jsonl"
    heldout_path.parent.mkdir(parents=True, exist_ok=True)
    with heldout_path.open("w", encoding="utf-8") as fh:
        for i in range(50):
            clip = collected[i]
            sess = ReplaySession(
                session_id=f"reazon-v06-heldout-{i:03d}",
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

    # 2) Clips 50..499 -> 400 ASR replay sessions (350 x 1-turn + 50 x 2-turn)
    asr_replay_path = root / "data/raw/reazon_v06_asr_replay.jsonl"
    asr_replay_path.parent.mkdir(parents=True, exist_ok=True)
    asr_sessions: list[ReplaySession] = []
    for k in range(350):
        clip = collected[50 + k]
        asr_sessions.append(
            ReplaySession(
                session_id=f"reazon-v06-asr-{k:03d}",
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
    for k in range(50):
        c1 = collected[400 + 2 * k]
        c2 = collected[400 + 2 * k + 1]
        asr_sessions.append(
            ReplaySession(
                session_id=f"reazon-v06-asr2-{k:03d}",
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

    # 3) Clips 500..649 -> 150 real-human StreamSessions (multi-prefix LISTEN + full SPEAK)
    duplex_replay_path = root / "data/raw/reazon_v06_duplex_replay.jsonl"
    duplex_sessions: list[StreamSession] = []
    for k, clip in enumerate(collected[500:650]):
        persona = TRAIN_PERSONAS[k % len(TRAIN_PERSONAS)]
        text = str(clip["transcription"])
        reply = REAL_DUPLEX_REACTIONS[k % len(REAL_DUPLEX_REACTIONS)].format(text=text)
        turns: list[StreamTurn] = []
        if clip.get("prefix_path"):
            turns.append(
                StreamTurn(
                    event=StreamEvent(
                        voice=VoiceInput(
                            status="speaking",
                            text=text[: max(3, len(text) // 2)],
                            audio_path=str(clip["prefix_path"]),
                        ),
                    ),
                    response=ModelAction(
                        thought="",
                        action="listen",
                        segments=[],
                    ),
                )
            )
        turns.append(
            StreamTurn(
                event=StreamEvent(
                    voice=VoiceInput(
                        status="complete",
                        text=text,
                        audio_path=str(clip["audio_path"]),
                    ),
                ),
                response=ModelAction(
                    thought="",
                    action="speak",
                    segments=[OutputSegment(kind="text", value=reply)],
                ),
            )
        )
        duplex_sessions.append(
            StreamSession(
                session_id=f"reazon-v06-duplex-{k:03d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="real_speech_duplex",
                turns=turns,
            )
        )
    with duplex_replay_path.open("w", encoding="utf-8") as fh:
        for sess in duplex_sessions:
            fh.write(sess.model_dump_json() + "\n")

    # 4) Merge with train_v05.jsonl -> data/processed/train_v06.jsonl
    v05_path = root / "data/processed/train_v05.jsonl"
    v05_lines = [l for l in v05_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_lines = [s.model_dump_json() for s in asr_sessions] + [
        s.model_dump_json() for s in duplex_sessions
    ]
    merged = v05_lines + new_lines
    rng = random.Random(args.seed)
    rng.shuffle(merged)
    out_path = root / "data/processed/train_v06.jsonl"
    out_path.write_text("\n".join(merged) + "\n", encoding="utf-8")

    real_pct = 100.0 * len(new_lines) / max(1, len(merged))
    print(f"Built {out_path}: {len(merged)} total ({len(v05_lines)} v05 + {len(new_lines)} real-speech = {real_pct:.1f}% new real speech)")
    print(f"Held-out Gate 1 eval: {heldout_path} (50 sessions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
