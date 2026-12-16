"""Quiet rooms after a conversation, at the levels real microphones show (-90 to -50 dBFS).

Nobody speaks in these clips, so the right answer is IDLE from the first tick to the last. The conversations
before them are those of the checked short turns, with their split.

    python make_silence.py <batch data dir> <out_dir>
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np

TICKS, STEP, PER_SCRIPT = 50, 3840, {"train": 3, "val": 6, "test": 6}


def room(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    n = TICKS * STEP
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / 16000)
    spec *= np.maximum(f, 40.0) ** (-rng.uniform(0.0, 1.0))  # white to pink
    if rng.random() < 0.4:  # mains hum
        hum = np.abs(f - rng.choice([50, 60]) * rng.integers(1, 4)) < 0.5
        spec[hum] *= rng.uniform(5, 40)
    x = np.fft.irfft(spec, n)
    level = float(rng.uniform(-90, -50))
    drift = np.interp(np.arange(n), np.linspace(0, n, 8), rng.uniform(-3, 3, 8))
    return x / np.sqrt((x**2).mean()) * 10 ** ((level + drift) / 20), level


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "system.txt", out / "system.txt")
    rng, rows = np.random.default_rng(91), []
    for line in open(src / "clips.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if c["source"] != "short_turns":
            continue
        for k in range(PER_SCRIPT[c["split"]]):
            x, level = room(rng)
            i = f"{c['script']}_quiet{k}"
            # Why dither: at -90 dBFS the signal is one 16-bit step, as it is from a real microphone.
            np.save(out / "wavs" / f"{i}.npy", np.round(x * 32767 + rng.uniform(-0.5, 0.5, x.size)).astype(np.int16))
            rows.append({"id": i, "script": c["script"], "source": "silence", "split": c["split"], "topic": c["topic"], "history": c["history"],
                         "expect": "idle", "audio": f"wavs/{i}.npy", "lead_ms": TICKS * 240.0, "speech_ms": 0.0, "n_chunks": TICKS, "level_db": round(level, 1)})
    (out / "clips.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print({s: sum(r["split"] == s for r in rows) for s in PER_SCRIPT})


if __name__ == "__main__":
    main()
