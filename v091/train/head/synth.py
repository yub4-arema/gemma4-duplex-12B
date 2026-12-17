"""Speak the Gemini Task head-training scripts and write manifest rows (same shape as manifest.py's).

    python v091/train/head/synth.py <received dir> <out dir> [--limit N]

Audio goes to <out>/wav/*.wav (stays out of git), rows to <out>/rows.jsonl. Voices are the training user voices
`spk_tr_*` minus every speaker that rail/data uses (manifest.excluded); the `spk_ev_*` and `ai_*` voices are never used.
Labels come from the timeline only: lead-in and speech length are measured on the synthesized clip, the silence after
the speech is drawn from 700-1600 ms. talks and short_reply are reply-worthy, short_wait is not.
TTS is speech.cpp (`speech.exe serve irodori-tts-v5:q8_0`, local GPU), started and stopped here.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "v091" / "src"))
sys.path.insert(0, str(ROOT / "v091" / "scripts"))
sys.path.insert(0, str(HERE))
from tofu_duplex import audio_dsp as dsp  # noqa: E402
import synth_dsp  # noqa: E402
import manifest as M  # noqa: E402

VOICES = ROOT / "v08_1" / "work" / "voices"  # read only
PORT = 18097
SPEECH_EXE = Path.home() / "AppData/Local/Programs/speech.cpp/current/speech.exe"
KINDS = {"talks.jsonl": ("talks", "t", True, 0.06), "short_reply.jsonl": ("short_reply", "r", True, 0.07), "short_wait.jsonl": ("short_wait", "w", False, 0.07)}


def key_val(key: str, share: float) -> bool:
    return (zlib.crc32(("val|" + key).encode()) % 1000) / 1000.0 < share


def speak(client: httpx.Client, base: str, model: str, voices: list[str], key: str, text: str) -> tuple[np.ndarray, str]:
    voice = voices[zlib.crc32(key.encode()) % len(voices)]
    for attempt in range(4):
        seed = zlib.crc32(f"{key}|{attempt}".encode()) % 900_000 + 100
        r = client.post(f"{base}/v1/audio/speech", json={"model": model, "input": text, "voice": voice, "seed": seed, "steps": 16, "response_format": "wav"})
        if r.status_code != 200:
            continue
        wav, sr = sf.read(io.BytesIO(r.content), dtype="float32", always_2d=True)
        speech = dsp.trim_to_speech(dsp.resample_to_16k(wav.mean(1), sr), margin_ms=15.0, rel_db=-32.0)
        rate = len(text) / max(1e-6, speech.size / 16000)
        if 2.0 <= rate <= 14.0:
            return speech, voice
    raise RuntimeError(f"TTS failed for {key}")


def main() -> None:
    src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    (out / "wav").mkdir(parents=True, exist_ok=True)
    skip_spk, _, _ = M.excluded()
    names = sorted(p.name.removesuffix(".voice.gguf") for p in VOICES.glob("spk_tr_*.voice.gguf"))
    names = [n for n in names if n not in skip_spk]
    assert names and not any(n.startswith(("spk_ev", "ai_")) for n in names)
    print(len(names), "training voices", flush=True)
    cmd = [str(SPEECH_EXE), "serve", "irodori-tts-v5:q8_0", "--device", "gpu", "--port", str(PORT)]
    for v in names:
        cmd += ["--add-voice", f"{v}={(VOICES / f'{v}.voice.gguf').relative_to(ROOT).as_posix()}"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=(out / "speech.log").open("w"))
    base, t0 = f"http://127.0.0.1:{PORT}", time.time()
    rows: list[dict] = []
    failed: list[str] = []
    try:
        for _ in range(600):
            try:
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        client = httpx.Client(timeout=300)
        model = httpx.get(f"{base}/v1/models", timeout=10).json()["data"][0]["id"]
        for fname, (kind, _p, reply, val_share) in KINDS.items():
            items = [json.loads(l) for l in (src / fname).read_text(encoding="utf-8-sig").splitlines() if l.strip()][:limit]
            for i, it in enumerate(items):
                done = out / "wav" / f"{it['id']}.wav"
                rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
                try:
                    speech, voice = speak(client, base, model, names, it["id"], it["text"])
                except RuntimeError:
                    failed.append(it["id"])
                    continue
                lead = float(rng.uniform(300, 900))
                tail = float(rng.uniform(700, 1600))
                y, meta = synth_dsp.render_point_audio(speech, lead, tail, rng)
                dsp.save_wav_pcm16(done, y)
                lead_in = float(meta.get("lead_in_ms", lead))
                rows.append({
                    "id": it["id"], "src": "head_gemini", "kind": kind, "audio": done.relative_to(ROOT).as_posix(),
                    "split": "val" if key_val(it["id"], val_share) else "train", "speaker": voice, "text": it["text"],
                    "lead_ms": lead_in, "end_ms": lead_in + speech.size / 16.0, "reply": reply,
                    "n_ticks": -(-int(y.size) // 3840), "system": None, "history": [],
                    "audio_sha256": hashlib.sha256(done.read_bytes()).hexdigest(),
                })
                if (i + 1) % 100 == 0:
                    print(fname, i + 1, f"{time.time() - t0:.0f}s", flush=True)
    finally:
        proc.terminate()
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print("done", len(rows), "failed", failed, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
