"""Batch GPU renderer using Irodori-TTS v5 Small with 12 diverse Japanese speaker/style captions.

Run inside the Irodori-TTS uv environment:
  uv run --no-sync --project C:\\Users\\tsuch\\dev\\tofu\\Irodori-TTS python ^
    C:\\Users\\tsuch\\dev\\tofu\\tofu-llm\\scripts\\render_irodori_batch.py ...
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import wave

# Allow running without installing tofu_llm or irodori_tts into the active venv
_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOFU_SRC = _REPO_ROOT / "src"
_IRODORI_ROOT = _REPO_ROOT.parent / "Irodori-TTS"
for _p in (_TOFU_SRC, _IRODORI_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    download_hf_checkpoint,
    save_wav,
)
from tofu_llm.schema import StreamSession

SPEAKER_PROFILES: list[tuple[str, str]] = [
    ("落ち着いた低めの声の男性", "穏やかに、自然な会話のテンポで話す"),
    ("明るく澄んだ声の若い女性", "親しみやすく、軽やかな会話調で話す"),
    ("気さくな男子大学生の声", "少し砕けた口調でテンポよく話す"),
    ("優しく柔らかな大人の女性の声", "ゆっくりと丁寧に語りかけるように話す"),
    ("張りのある元気な若い男性の声", "ハキハキと快活に話す"),
    ("静かで繊細な若い女性の声", "少し控えめに、落ち着いた声色で話す"),
    ("少しハスキーな大人の男性の声", "肩の力を抜いて淡々と話す"),
    ("活発で表情豊かな若い女性の声", "楽しそうに少し抑揚をつけて話す"),
    ("温かみのある年長女性の声", "安心感のある落ち着いた話し方で話す"),
    ("知的で明瞭な男性の声", "無駄なくはっきりとした会話口調で話す"),
    ("リラックスした大人の女性の声", "深夜の雑談のようにゆるやかに話す"),
    ("軽快で人懐っこい若い男性の声", "テンポよく少し弾むように話す"),
]


def _pick_profile(session_id: str, seed: int) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}:{session_id}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % len(SPEAKER_PROFILES)
    return SPEAKER_PROFILES[idx]


def _convert_to_16k_mono_pcm(src_wav: Path, dst_wav: Path, ffmpeg_bin: str) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_wav),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        check=True,
    )
    with wave.open(str(dst_wav), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getnframes() < 400:
            raise ValueError(f"Invalid rendered WAV {dst_wav}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch render Duplex StreamSession WAVs with Irodori-TTS v5.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, default=Path("data/audio"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", default="Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only")
    parser.add_argument("--audio-ratio", type=float, default=0.85)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=404)
    args = parser.parse_args()

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    sessions = [
        StreamSession.model_validate_json(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print(f"Loading Irodori-TTS runtime ({args.checkpoint}) for {len(sessions)} sessions...", flush=True)
    t_load = time.perf_counter()
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=download_hf_checkpoint(args.checkpoint),
            model_device="cuda",
            model_precision="bf16",
            codec_device="cuda",
            codec_precision="bf16",
        )
    )
    print(f"Loaded Irodori-TTS runtime in {time.perf_counter() - t_load:.1f}s", flush=True)

    rng = random.Random(args.seed)
    root = args.project_root.resolve()
    audio_dir = args.audio_dir.resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    skipped_reuse = 0
    failed = 0
    updated_sessions: list[StreamSession] = []
    t_start = time.perf_counter()

    for s_idx, sess in enumerate(sessions, start=1):
        sess_copy = sess.model_copy(deep=True)
        sess_dir = audio_dir / sess_copy.session_id
        voice_cap, style_cap = _pick_profile(sess_copy.session_id, args.seed)
        sess_seed_base = int.from_bytes(
            hashlib.sha256(f"{args.seed}:{sess_copy.session_id}".encode("utf-8")).digest()[:4],
            "little",
        ) % 100000

        for t_idx, turn in enumerate(sess_copy.turns):
            v = turn.event.voice
            if v is None or not (v.text and v.text.strip()):
                continue
            if rng.random() > args.audio_ratio:
                continue

            sess_dir.mkdir(parents=True, exist_ok=True)
            wav_file = sess_dir / f"turn_{t_idx:03d}.wav"
            if wav_file.exists() and wav_file.stat().st_size > 1000:
                skipped_reuse += 1
            else:
                tmp_48k: Path | None = None
                try:
                    req = SamplingRequest(
                        text=v.text.strip(),
                        voice_caption=voice_cap,
                        style_caption=style_cap,
                        num_steps=args.steps,
                        seed=sess_seed_base + t_idx,
                    )
                    result = runtime.synthesize(req)
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        tmp_48k = Path(tf.name)
                    save_wav(str(tmp_48k), result.audio, result.sample_rate)
                    _convert_to_16k_mono_pcm(tmp_48k, wav_file, ffmpeg_bin)
                    rendered += 1
                except Exception as exc:
                    failed += 1
                    wav_file.unlink(missing_ok=True)
                    print(
                        f"[WARN] Irodori failed {sess_copy.session_id}#t{t_idx} ({v.text[:25]!r}): {exc}",
                        flush=True,
                    )
                    continue
                finally:
                    if tmp_48k is not None:
                        tmp_48k.unlink(missing_ok=True)

            try:
                v.audio_path = wav_file.resolve().relative_to(root).as_posix()
            except ValueError:
                v.audio_path = wav_file.as_posix()

        updated_sessions.append(sess_copy)
        if s_idx % 5 == 0 or s_idx == len(sessions):
            torch.cuda.empty_cache()
            elapsed = time.perf_counter() - t_start
            print(
                f"[{s_idx}/{len(sessions)}] rendered={rendered} reused={skipped_reuse} failed={failed} elapsed={elapsed:.1f}s",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for s in updated_sessions:
            fh.write(s.model_dump_json() + "\n")
    print(f"Done: {rendered} rendered, {skipped_reuse} reused, {failed} failed -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
