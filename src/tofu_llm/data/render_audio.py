"""Render synthetic StreamSession voice turns into 16kHz mono PCM WAV chunks.

Supports:
- `--backend edge_tts`: Multi-speaker Japanese Neural TTS via `edge-tts` + `ffmpeg` (7 voices + rate/pitch variation).
- `--backend openai_tts`: Works with Irodori-TTS (`/v1/audio/speech`) or any OpenAI-compatible TTS API.
- `--backend silence_mock`: Generates deterministic 16kHz mono PCM WAV files offline for smoke/unit tests.

Always keeps `voice.text` alongside `voice.audio_path` so training and runtime context compaction
can mix active `<|audio|>` turns (~75-80%) and compacted text turns (~20-25%) seamlessly.
"""

from __future__ import annotations

import argparse
from array import array
import asyncio
import hashlib
import io
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import wave

import httpx

from tofu_llm.schema import StreamSession

TARGET_SAMPLE_RATE = 16000

JAPANESE_EDGE_VOICES: list[str] = [
    "ja-JP-NanamiNeural",
    "ja-JP-KeitaNeural",
]
_EDGE_RATES = ["-14%", "-7%", "+0%", "+8%", "+16%"]
_EDGE_PITCHES = ["-10Hz", "-4Hz", "+0Hz", "+4Hz", "+10Hz"]


def resample_pcm16_mono_to_16k(wav_bytes: bytes) -> bytes:
    """Convert arbitrary mono/stereo 16-bit PCM WAV bytes into 16kHz mono 16-bit PCM WAV."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        raw = w.readframes(nframes)

    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sw}")

    samples = array("h")
    samples.frombytes(raw)
    if ch > 1:
        mono = array("h", (int(sum(samples[i : i + ch]) / ch) for i in range(0, len(samples), ch)))
    else:
        mono = samples

    if sr != TARGET_SAMPLE_RATE and len(mono) > 0:
        out_len = max(1, int(round(len(mono) * TARGET_SAMPLE_RATE / sr)))
        if sr % TARGET_SAMPLE_RATE == 0:
            step = sr // TARGET_SAMPLE_RATE
            resampled = array("h", mono[::step])
        else:
            ratio = (len(mono) - 1) / max(1, out_len - 1)
            resampled = array("h")
            for i in range(out_len):
                pos = i * ratio
                idx = int(pos)
                frac = pos - idx
                nxt = min(idx + 1, len(mono) - 1)
                val = int(round(mono[idx] * (1.0 - frac) + mono[nxt] * frac))
                resampled.append(max(-32768, min(32767, val)))
        mono = resampled

    out = io.BytesIO()
    with wave.open(out, "wb") as w_out:
        w_out.setnchannels(1)
        w_out.setsampwidth(2)
        w_out.setframerate(TARGET_SAMPLE_RATE)
        w_out.writeframes(mono.tobytes())
    return out.getvalue()


def make_silence_wav_16k(duration_s: float = 0.6) -> bytes:
    """Create a valid 16kHz mono 16-bit silent WAV buffer (for offline smoke/unit tests)."""
    n_samples = max(160, int(round(duration_s * TARGET_SAMPLE_RATE)))
    pcm = array("h", [0] * n_samples)
    out = io.BytesIO()
    with wave.open(out, "wb") as w_out:
        w_out.setnchannels(1)
        w_out.setsampwidth(2)
        w_out.setframerate(TARGET_SAMPLE_RATE)
        w_out.writeframes(pcm.tobytes())
    return out.getvalue()


def synthesize_tts_wav_16k(
    client: httpx.Client,
    tts_url: str,
    text: str,
    voice: str = "default",
    model: str = "tts-1",
    speed: float = 1.0,
) -> bytes:
    """Request speech WAV from Irodori-TTS or OpenAI-compatible `/v1/audio/speech`."""
    payload = {
        "model": model,
        "voice": voice,
        "input": text,
        "speed": speed,
        "response_format": "wav",
    }
    resp = client.post(tts_url, json=payload, timeout=120.0)
    resp.raise_for_status()
    return resample_pcm16_mono_to_16k(resp.content)


def _session_edge_profile(session_id: str, seed: int) -> tuple[str, str, str]:
    """Deterministically pick a Japanese speaker voice, rate, and pitch per session."""
    digest = hashlib.sha256(f"{seed}:{session_id}".encode("utf-8")).digest()
    voice = JAPANESE_EDGE_VOICES[int.from_bytes(digest[0:4], "little") % len(JAPANESE_EDGE_VOICES)]
    rate = _EDGE_RATES[int.from_bytes(digest[4:8], "little") % len(_EDGE_RATES)]
    pitch = _EDGE_PITCHES[int.from_bytes(digest[8:12], "little") % len(_EDGE_PITCHES)]
    return voice, rate, pitch


async def _synthesize_edge_tts_batch(
    jobs: list[tuple[str, str, str, str, Path]],
    concurrency: int,
) -> None:
    import edge_tts

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH; required for edge_tts -> 16kHz WAV conversion")

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(text: str, voice: str, rate: str, pitch: str, wav_path: Path) -> None:
        async with sem:
            last_err: Exception | None = None
            for attempt in range(3):
                tmp_mp3: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                        tmp_mp3 = Path(tf.name)
                    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                    await comm.save(str(tmp_mp3))
                    subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-loglevel",
                            "error",
                            "-i",
                            str(tmp_mp3),
                            "-ar",
                            str(TARGET_SAMPLE_RATE),
                            "-ac",
                            "1",
                            "-c:a",
                            "pcm_s16le",
                            str(wav_path),
                        ],
                        check=True,
                    )
                    return
                except Exception as exc:
                    last_err = exc
                    if wav_path.exists():
                        wav_path.unlink(missing_ok=True)
                    await asyncio.sleep(0.5 * (attempt + 1))
                finally:
                    if tmp_mp3 is not None:
                        tmp_mp3.unlink(missing_ok=True)
            raise RuntimeError(f"edge_tts failed for {wav_path}: {last_err}") from last_err

    await asyncio.gather(*(_run_one(*job) for job in jobs))


def render_sessions_audio(
    sessions: list[StreamSession],
    audio_dir: Path,
    audio_ratio: float = 0.8,
    backend: str = "edge_tts",
    tts_url: str = "http://127.0.0.1:8081/v1/audio/speech",
    voice: str = "default",
    tts_model: str = "tts-1",
    seed: int = 42,
    concurrency: int = 8,
    path_relative_to: Path | None = None,
) -> tuple[list[StreamSession], int]:
    """Render eligible voice turns to 16kHz WAV files and attach `audio_path`."""
    rng = random.Random(seed)
    audio_dir.mkdir(parents=True, exist_ok=True)
    rendered_count = 0
    updated_sessions: list[StreamSession] = []
    edge_jobs: list[tuple[str, str, str, str, Path]] = []

    with httpx.Client() as client:
        for session in sessions:
            sess_copy = session.model_copy(deep=True)
            sess_dir = audio_dir / sess_copy.session_id
            edge_voice, edge_rate, edge_pitch = _session_edge_profile(sess_copy.session_id, seed)

            for idx, turn in enumerate(sess_copy.turns):
                v = turn.event.voice
                if v is None or not (v.text and v.text.strip()):
                    continue
                if rng.random() > audio_ratio:
                    continue

                sess_dir.mkdir(parents=True, exist_ok=True)
                wav_file = sess_dir / f"turn_{idx:03d}.wav"
                if not wav_file.exists():
                    if backend == "silence_mock":
                        dur = max(0.4, min(3.5, len(v.text) * 0.08))
                        wav_file.write_bytes(make_silence_wav_16k(dur))
                    elif backend == "openai_tts":
                        wav_bytes = synthesize_tts_wav_16k(
                            client=client,
                            tts_url=tts_url,
                            text=v.text,
                            voice=voice,
                            model=tts_model,
                        )
                        wav_file.write_bytes(wav_bytes)
                    elif backend == "edge_tts":
                        edge_jobs.append((v.text, edge_voice, edge_rate, edge_pitch, wav_file))
                    else:
                        raise ValueError(f"Unsupported backend: {backend}")

                if path_relative_to is not None:
                    try:
                        stored_path = wav_file.resolve().relative_to(path_relative_to.resolve()).as_posix()
                    except ValueError:
                        stored_path = wav_file.as_posix()
                else:
                    stored_path = wav_file.as_posix()

                v.audio_path = stored_path
                rendered_count += 1
            updated_sessions.append(sess_copy)

    if edge_jobs:
        asyncio.run(_synthesize_edge_tts_batch(edge_jobs, concurrency=concurrency))

    return updated_sessions, rendered_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Render StreamSession voice turns into 16kHz WAV files.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Input script JSONL path(s)")
    parser.add_argument("--out", type=Path, default=Path("data/raw/synth_audio.jsonl"))
    parser.add_argument("--audio-dir", type=Path, default=Path("data/audio"))
    parser.add_argument("--backend", choices=["edge_tts", "openai_tts", "silence_mock"], default="edge_tts")
    parser.add_argument("--tts-url", default="http://127.0.0.1:8081/v1/audio/speech")
    parser.add_argument("--voice", default="default")
    parser.add_argument("--tts-model", default="tts-1")
    parser.add_argument("--audio-ratio", type=float, default=0.8)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sessions: list[StreamSession] = []
    for in_path in args.input:
        for line in in_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sessions.append(StreamSession.model_validate_json(line))

    updated, rendered = render_sessions_audio(
        sessions=sessions,
        audio_dir=args.audio_dir,
        audio_ratio=args.audio_ratio,
        backend=args.backend,
        tts_url=args.tts_url,
        voice=args.voice,
        tts_model=args.tts_model,
        seed=args.seed,
        concurrency=args.concurrency,
        path_relative_to=Path.cwd(),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for s in updated:
            fh.write(s.model_dump_json() + "\n")

    print(f"Rendered {rendered} audio chunks across {len(updated)} sessions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
