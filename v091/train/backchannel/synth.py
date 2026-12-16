"""Speak the Gemini Task scripts with the user voices and render them like v0.9.0's clips (local, speech.exe).

    python synth.py <checked batch dir> <out_dir>

Writes `<out>/clips.jsonl`, `<out>/clean/*.wav` (for the aligner) and `<out>/wavs/*.npy` (int16, 16 kHz).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import zlib

import httpx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "v091" / "src"))
from tofu_duplex import audio_dsp as dsp  # noqa: E402

VOICES = ROOT / "v08_1" / "work" / "voices"
DATA = ROOT / "v09" / "data" / "duplex_v2"  # read only
STEP = 3840
PORT = 18095
NGRAM = 8


def grams(text: str) -> set[str]:
    text = re.sub(r"[、。！？\s]", "", text)
    return {text[i : i + NGRAM] for i in range(len(text) - NGRAM + 1)}


def load_scripts(batch: Path) -> list[dict]:
    """One entry per spoken text. A text sharing 8 characters with eval_v2 is dropped (docs/02-dataset-policy.md)."""
    evaluated: set[str] = set()
    for line in open(DATA / "eval_v2.jsonl", encoding="utf-8"):
        row = json.loads(line)
        for text in (row.get("full_text"), row.get("heard_text"), *(h.get("user_text") for h in row["history"])):
            evaluated |= grams(text or "")
    skip = batch / "excluded.txt"  # written by gemini_task/check_batches.py
    excluded = set(skip.read_text(encoding="utf-8").split()) if skip.exists() else set()
    out = []
    for name, fields in (("talks", ("text",)), ("interrupts", ("backchannel", "barge_in")), ("short_turns", ("text",))):
        for line in open(batch / f"{name}.jsonl", encoding="utf-8-sig"):
            row = json.loads(line)
            if row["id"] in excluded:
                print("dropped (shares 12 characters with another split):", row["id"], flush=True)
                continue
            if any(grams(row[f]) & evaluated for f in fields):
                print("dropped (shares 8 characters with eval_v2):", row["id"], flush=True)
                continue
            extra = {k: row[k] for k in ("kind", "style", "expect", "topic", "ai_text", "history") if k in row}
            out += [{"id": f"{row['id']}_{f}", "script": row["id"], "source": name, "field": f, "split": row["split"], "audio_text": row[f], **extra} for f in fields]
    return out


def main() -> None:
    batch, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "clean").mkdir(parents=True, exist_ok=True)
    (out / "wavs").mkdir(exist_ok=True)
    names = sorted(p.name.removesuffix(".voice.gguf") for p in VOICES.glob("spk_tr_*.voice.gguf"))
    held = {"val": names[3::12], "test": names[9::12]}  # voices that training never hears
    pools = {**held, "train": [v for v in names if v not in held["val"] + held["test"]]}
    rows = load_scripts(batch)
    for row in rows:
        # Why by script: a backchannel and an interruption in one voice cannot be told apart by the speaker.
        row["speaker"] = pools[row["split"]][zlib.crc32(row["script"].encode()) % len(pools[row["split"]])]
    print(len(rows), "clips", flush=True)
    cmd = [str(Path.home() / "AppData/Local/Programs/speech.cpp/current/speech.exe"), "serve", "irodori-tts-v5:q8_0", "--device", "gpu", "--port", str(PORT)]
    for v in names:
        cmd += ["--add-voice", f"{v}={(VOICES / f'{v}.voice.gguf').relative_to(ROOT).as_posix()}"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=(out / "speech.log").open("w"))
    base, t0, n_bad = f"http://127.0.0.1:{PORT}", time.time(), 0
    try:
        for _ in range(600):
            try:
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        model = httpx.get(f"{base}/v1/models", timeout=10).json()["data"][0]["id"]
        with httpx.Client(timeout=300) as client, (out / "clips.jsonl").open("w", encoding="utf-8", newline="\n") as index:
            for n, row in enumerate(rows, 1):
                clean = out / "clean" / f"{row['id']}.wav"
                for attempt in range(3):
                    if clean.exists():
                        speech = dsp.read_wav_16k(clean)
                        break
                    seed = zlib.crc32(f"{row['id']}|{attempt}".encode()) % 900_000 + 100
                    r = client.post(f"{base}/v1/audio/speech", json={"model": model, "input": row["audio_text"], "voice": row["speaker"], "seed": seed, "steps": 16, "response_format": "wav"})
                    if r.status_code != 200:
                        continue
                    wav, sr = sf.read(io.BytesIO(r.content), dtype="float32", always_2d=True)
                    speech = dsp.trim_to_speech(dsp.resample_to_16k(wav.mean(1), sr), margin_ms=15.0, rel_db=-32.0)
                    if 2.0 <= len(row["audio_text"]) / (speech.size / 16000) <= 13.0:
                        dsp.save_wav_pcm16(clean, speech)
                        break
                else:
                    n_bad += 1
                    continue
                rng = np.random.default_rng(zlib.crc32(row["id"].encode()))
                lead = float(rng.uniform(300, 900))
                y, meta = dsp.render_point_audio(speech, lead, float(rng.uniform(700, 1500)), rng)
                pad = (-y.size) % STEP
                y = np.concatenate([y, dsp.ensure_comfort_floor(np.zeros(pad, np.float32), rng)])
                np.save(out / "wavs" / f"{row['id']}.npy", (np.clip(y, -1, 1) * 32767).astype(np.int16))
                row |= {"audio": f"wavs/{row['id']}.npy", "lead_ms": meta.get("lead_in_ms", lead), "n_chunks": y.size // STEP, "speech_ms": speech.size / 16.0}
                index.write(json.dumps(row, ensure_ascii=False) + "\n")
                if n % 100 == 0:
                    print(n, f"bad={n_bad} {time.time() - t0:.0f}s", flush=True)
    finally:
        proc.terminate()
    print("done bad", n_bad, flush=True)


if __name__ == "__main__":
    main()
