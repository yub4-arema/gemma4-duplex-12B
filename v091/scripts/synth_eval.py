"""Speak the checked Gemini Task eval scripts with held-out voices and write the audio and rows for rail/data/.

    python v091/scripts/synth_eval.py <checked script dir> <out dir> [--limit N]

Audio goes to <out>/wav/*.wav (user voices; stays out of git), the rows to <out>/rows/<kind>.jsonl with the SHA-256
of every wav. Moving the rows to rail/data/ is a separate, reviewed step. Voices are the `ai_ev_*` ones, which no
training run hears. TTS is speech.cpp (`speech.exe serve irodori-tts-v5:q8_0`, local GPU), started and stopped here.
The silence after a scene (SILENCE_MS, 10 s) is the user's choice and the same value as rail/checks/_common.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v091" / "src"))
from tofu_duplex import audio_dsp as dsp  # noqa: E402
import synth_dsp  # noqa: E402

VOICES = ROOT / "v08_1" / "work" / "voices"  # read only
PORT = 18096
SILENCE_MS = 10000.0
SPEECH_EXE = Path.home() / "AppData/Local/Programs/speech.cpp/current/speech.exe"


def rows_of(folder: Path, name: str) -> list[dict]:
    return [json.loads(l) for l in (folder / name).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


class Voice:
    def __init__(self, names: list[str], base: str, model: str) -> None:
        self.names, self.base, self.model, self.client = names, base, model, httpx.Client(timeout=300)

    def speak(self, key: str, text: str) -> np.ndarray:
        voice = self.names[zlib.crc32(key.split("#")[0].encode()) % len(self.names)]
        for attempt in range(3):
            seed = zlib.crc32(f"{key}|{attempt}".encode()) % 900_000 + 100
            r = self.client.post(f"{self.base}/v1/audio/speech", json={"model": self.model, "input": text, "voice": voice, "seed": seed, "steps": 16, "response_format": "wav"})
            if r.status_code != 200:
                continue
            wav, sr = sf.read(io.BytesIO(r.content), dtype="float32", always_2d=True)
            speech = dsp.trim_to_speech(dsp.resample_to_16k(wav.mean(1), sr), margin_ms=15.0, rel_db=-32.0)
            if 2.0 <= len(text) / (speech.size / 16000) <= 13.0:
                return speech
        raise RuntimeError(f"TTS failed for {key}")


def save(out: Path, name: str, y: np.ndarray) -> tuple[str, str]:
    path = out / "wav" / f"{name}.wav"
    dsp.save_wav_pcm16(path, y)
    return f"wav/{name}.wav", hashlib.sha256(path.read_bytes()).hexdigest()


def render(voice: Voice, key: str, text: str, tail_ms: float) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    speech = voice.speak(key, text)
    lead = float(rng.uniform(300, 900))
    y, meta = synth_dsp.render_point_audio(speech, lead, tail_ms, rng)
    return y, float(meta.get("lead_in_ms", lead)), speech.size / 16.0


def silence(key: str, ms: float) -> np.ndarray:
    return dsp.ensure_comfort_floor(np.zeros(int(ms * 16), np.float32), np.random.default_rng(zlib.crc32(key.encode())))


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    (out / "wav").mkdir(parents=True, exist_ok=True)
    (out / "rows").mkdir(exist_ok=True)
    names = sorted(p.name.removesuffix(".voice.gguf") for p in VOICES.glob("ai_ev_*.voice.gguf"))
    cmd = [str(SPEECH_EXE), "serve", "irodori-tts-v5:q8_0", "--device", "gpu", "--port", str(PORT)]
    for v in names:
        cmd += ["--add-voice", f"{v}={(VOICES / f'{v}.voice.gguf').relative_to(ROOT).as_posix()}"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=(out / "speech.log").open("w"))
    base, t0 = f"http://127.0.0.1:{PORT}", time.time()
    try:
        for _ in range(600):
            try:
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        voice = Voice(names, base, httpx.get(f"{base}/v1/models", timeout=10).json()["data"][0]["id"])
        print(f"server ready {time.time() - t0:.0f}s, {len(names)} voices", flush=True)
        out_rows: dict[str, list[dict]] = {k: [] for k in ("initiative", "continuation", "interrupts", "blind_scenarios")}
        for r in rows_of(src, "initiative.jsonl")[:limit]:
            hist = r["history"]
            if hist[-1]["role"] == "user":
                y, lead, sp = render(voice, r["id"], hist[-1]["text"], SILENCE_MS)
                hist = hist[:-1]
            else:
                y, lead, sp = silence(r["id"], SILENCE_MS), 0.0, 0.0
            a, h = save(out, r["id"], y)
            out_rows["initiative"].append({"id": r["id"], "expect": r["expect"], "history": hist, "last_role": r["history"][-1]["role"], "audio": a, "audio_sha256": h, "silence_from_ms": lead + sp})
        for r in rows_of(src, "continuation.jsonl")[:limit]:
            a, h = save(out, r["id"], silence(r["id"], SILENCE_MS))
            out_rows["continuation"].append({"id": r["id"], "expect": r["expect"], "cut": r["cut"], "history": [*r["history"], {"role": "model", "text": r["model_text"]}], "audio": a, "audio_sha256": h})
        for r in rows_of(src, "interrupts.jsonl")[:limit]:
            for kind in ("barge_in", "backchannel"):
                y, lead, sp = render(voice, f"{r['id']}#{kind}", r[kind], 1000.0)
                a, h = save(out, f"{r['id']}_{kind}", y)
                out_rows["interrupts"].append({"id": f"{r['id']}_{kind}", "kind": kind, "ai_text": r["ai_text"], "lead_in_ms": lead, "speech_ms": sp, "audio": a, "audio_sha256": h})
        for r in rows_of(src, "blind_scenarios.jsonl")[:limit]:
            turns = []
            for i, t in enumerate(r["user_turns"]):
                y, lead, sp = render(voice, f"{r['id']}#{i}", t, 1500.0)
                a, h = save(out, f"{r['id']}_t{i}", y)
                turns.append({"audio": a, "audio_sha256": h, "lead_in_ms": lead, "speech_ms": sp})
            out_rows["blind_scenarios"].append({"id": r["id"], "tags": r["tags"], "barge_in_turns": r["barge_in_turns"], "turns": turns})
        for k, rows in out_rows.items():
            (out / "rows" / f"{k}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
        print("done", {k: len(v) for k, v in out_rows.items()}, f"{time.time() - t0:.0f}s total", flush=True)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
