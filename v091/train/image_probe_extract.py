"""Per-tick hidden states of the v0.9.0 probe clips, heard with a still image in the context.

Clips, labels and histories are the ones v0.9.0 trained on (read-only, under `v09/`); only the image
is new. The clips run through the real `DuplexSession`, so training sees the KV layout of production.

    python v091/train/image_probe_extract.py images <raw_dir> <npz_dir>      (needs Pillow)
    python v091/train/image_probe_extract.py extract <npz_dir> <out_dir> val train
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

V091 = Path(__file__).resolve().parents[1]
V09 = V091.parent / "v09"
sys.path[:0] = [str(V091 / "src"), str(V091 / "scripts")]

SHARD = 250
IDLE, LISTEN, SPEAK, YIELD = range(4)
# How many clips of each (file, state) to hear; None takes all. Listening lost more to images.
TRAIN_QUOTA = {("v2", 10): 2700, ("v4", 10): 1100, ("v2", 11): 1000, ("v4", 11): 1300}


def prepare_images(raw: Path, out: Path) -> None:
    """Sizes and crops a user would show: whole pages, slide-shaped crops, long side 640-1280."""
    from PIL import Image

    rng = np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(raw.glob("*.img")):
        im = Image.open(path).convert("RGB")
        if im.height > im.width and rng.random() < 0.6:
            h = min(im.height, round(im.width * 9 / 16))
            top = int(rng.integers(0, im.height - h + 1))
            im = im.crop((0, top, im.width, top + h))
        scale = int(rng.choice([1280, 1280, 1280, 960, 640])) / max(im.size)
        im = im.resize((max(56, round(im.width * scale)), max(56, round(im.height * scale))))
        np.save(out / f"{path.stem}.npy", np.asarray(im, dtype=np.uint8))


def tick_label(rec: dict[str, Any], t_ms: float) -> int:
    """The labels v0.9.0 trained on: span-labeled clips (v4) and single-utterance clips (v2)."""
    m = rec.get("meta") or {}
    spans, playing = m.get("spans"), int(rec["evt_id"]) == 11
    if spans is not None:
        if playing:
            if any(k == "barge" and t_ms - a > 200.0 for a, _, k in spans):
                return YIELD
            return LISTEN if any(a < t_ms and (k == "barge" or t_ms <= b + 480.0) for a, b, k in spans) else IDLE
        if not spans or t_ms <= spans[0][0]:
            return IDLE
        return SPEAK if t_ms >= spans[-1][1] + 120.0 else LISTEN
    cat, lead = rec["category"], float(m.get("lead_in_ms") or 0.0)
    if cat == "idle" or t_ms <= lead:
        return IDLE
    if cat in ("listen", "play_listen"):
        return LISTEN
    if cat == "yield":
        return LISTEN if t_ms - lead < 200.0 else YIELD
    dur = float(m.get("speech_dur_ms") or 0.0)
    end = lead + dur if dur > 0 else max(0.0, float(m.get("total_ms") or 0.0) - float(m.get("measured_pause_ms") or 0.0))
    return SPEAK if t_ms >= end + 120.0 else LISTEN


def load_records(split: str) -> list[dict[str, Any]]:
    read = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = json.loads((V09 / "work/option_c_v3/system_prompts.json").read_text(encoding="utf-8"))[split]
    v2 = read(V09 / "data/duplex_v2" / f"{split}.jsonl")
    ids = np.random.default_rng(41).permutation(len(v2)) % len(pool)
    v2 = [{**r, "system_text": pool[i], "set": "v2"} for r, i in zip(v2, ids)]
    v4 = [{**r, "set": "v4"} for r in read(V09 / "work/option_c_v4/data" / f"{split}.jsonl")]
    rows = [r for r in v2 + v4 if r.get("audio_path") and r.get("evt_id") is not None]
    rng = np.random.default_rng(91)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    if split == "train":
        left, kept = dict(TRAIN_QUOTA), []
        for r in rows:
            key = (r["set"], int(r["evt_id"]))
            if left[key] > 0:
                left[key] -= 1
                kept.append(r)
        rows = kept
    return rows


class Recorder:
    """Stands in for the probe and keeps the hidden states of every tick."""

    embedding_dim = 3840

    def __init__(self) -> None:
        self.ticks: list[np.ndarray] = []

    def reset_state(self, state_name: str | None = None) -> None:
        pass

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        self.ticks.append(np.array(emb_frames, dtype=np.float32))
        return {9: 0.0, 14: 0.0, 12: 0.0, 15: 0.0}


def trim_memory() -> None:
    """Release the mapped GGUF pages after the GPU upload (about 6 GB)."""
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    k32.K32EmptyWorkingSet(k32.GetCurrentProcess())


def extract(image_dir: Path, out: Path, splits: list[str]) -> None:
    import eval_gates as g
    from tofu_duplex import audio_dsp as dsp
    from tofu_duplex.llama_engine import Gemma4AudioEngine
    from tofu_duplex.protocol import ACT_LISTEN
    from tofu_duplex.session import DuplexSession, SessionConfig

    paths = sorted(image_dir.glob("*.npy"))
    order = np.random.default_rng(5).permutation(len(paths))
    n_val = len(paths) // 5
    pools = {"val": [paths[i] for i in order[:n_val]], "train": [paths[i] for i in order[n_val:]]}
    args = g.parse_args(["--mode", "gate2", "--probe-dir", str(V09 / "work/probe_bundles/option_c_v4")])
    with Gemma4AudioEngine(g._option_c_engine_config(args)) as eng:
        trim_memory()
        encoded: dict[Path, Any] = {}

        def show(sess: Any, path: Path) -> None:
            if path not in encoded:
                encoded[path] = eng.encode_image(np.load(path))
            sess.show_image(encoded[path])

        for split in splits:
            rows, pool = load_records(split), pools[split]
            (out / split).mkdir(parents=True, exist_ok=True)
            t0, done = time.perf_counter(), 0
            for first in range(0, len(rows), SHARD):
                path = out / split / f"{first:05d}.npz"
                if path.exists():
                    continue
                last1, mean6, labels, states, metas = [], [], [], [], []
                for c, rec in enumerate(rows[first : first + SHARD], start=first):
                    rng = np.random.default_rng([7, c, len(split)])
                    probe, playing = Recorder(), int(rec["evt_id"]) == 11
                    images = [pool[i] for i in rng.integers(0, len(pool), 2)]
                    plain_start = DuplexSession.start

                    class Shown(DuplexSession):
                        def start(self, playing: bool = False, keep_image: bool = False) -> None:
                            plain_start(self, playing, keep_image)
                            if not playing:
                                show(self, images[0])

                    plain, g.DuplexSession = g.DuplexSession, Shown
                    try:
                        sess = g._prime_session(
                            eng, rec.get("system_text") or "", rec.get("history") or [], V09, playing,
                            SessionConfig(), 3000 + c, probe=probe,
                        )
                    finally:
                        g.DuplexSession = plain
                    if not playing and rng.random() < 0.2:
                        show(sess, images[1])  # the slide was changed before this turn
                    if rec["set"] == "v2":
                        pcm = g._load_pcm_16k_floored(V09 / rec["audio_path"], seed=2000 + c)
                    else:
                        pcm = dsp.read_wav_16k(V09 / rec["audio_path"])
                    probe.ticks.clear()
                    for chunk in g._step_chunks(g._pad_to_frame(pcm)):
                        sess.step_audio(chunk, force_decision=ACT_LISTEN, auto=False)
                    start = len(labels)
                    for t, frames in enumerate(probe.ticks):
                        last1.append(frames[-1].astype(np.float16))
                        mean6.append(frames.mean(axis=0).astype(np.float16))
                        labels.append(tick_label(rec, (t + 1) * 240.0))
                    m = rec.get("meta") or {}
                    has_image = any(isinstance(k, tuple) and k[0] == "image" for k in sess._kv_tokens)
                    metas.append({
                        "id": rec["id"], "category": rec["category"], "subtype": rec["subtype"], "set": rec["set"],
                        "evt_id": int(rec["evt_id"]), "lead_in_ms": m.get("lead_in_ms"), "speech_dur_ms": m.get("speech_dur_ms"),
                        "total_ms": m.get("total_ms"), "measured_pause_ms": m.get("measured_pause_ms"), "spans": m.get("spans"),
                        "has_image": has_image, "start": start, "end": len(labels),
                    })
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, last1=np.stack(last1), mean6=np.stack(mean6), label=np.asarray(labels, np.int8),
                         meta=np.array(json.dumps(metas, ensure_ascii=False)))
                tmp.replace(path)
                done += len(metas)
                print(f"[{split}] {first + len(metas)}/{len(rows)} {time.perf_counter() - t0:.0f}s "
                      f"no-image {sum(not x['has_image'] for x in metas)}", flush=True)


if __name__ == "__main__":
    mode, a, b, *rest = sys.argv[1:]
    prepare_images(Path(a), Path(b)) if mode == "images" else extract(Path(a), Path(b), rest)
