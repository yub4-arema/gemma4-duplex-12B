"""Hidden-state features of every 240 ms tick of the manifest clips, through the real `DuplexSession`.

    python extract.py <manifest.jsonl> <out_prefix> <worker> <n_workers> --model M --mmproj P [--limit N]

The session is the product's (the same KV layout, system prompt, comfort floor). A recording probe stands in for the
head: it keeps what the head would read, `pool6_mean_last` = [mean of the tick's frames, last frame], as float16.
Decisions are forced to LISTEN so that the clip is heard to its end. Output: <out_prefix>_w<worker>.npz, id -> [ticks, 7680].
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "v091" / "src"))

from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, EVT_LISTENING, HistoryTurn  # noqa: E402
from tofu_duplex.protocol import DEFAULT_TALK_PROMPT  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

STEP = 3840


class Recorder:
    """Stands in for the probe: keeps the pooled features of each tick."""

    embedding_dim = 3840

    def __init__(self) -> None:
        self.ticks: list[np.ndarray] = []

    def reset_state(self, state_name: str | None = None) -> None:
        pass

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        e = np.asarray(emb_frames, dtype=np.float32)
        self.ticks.append(np.concatenate([e.mean(0), e[-1]]).astype(np.float16))
        return {ACT_IDLE: 0.0, ACT_LISTEN: 0.0, ACT_SPEAK: 0.0, ACT_YIELD: 0.0}


def load_pcm(path: Path, seed: int) -> np.ndarray:
    if path.suffix == ".npy":
        raw = np.load(path)
        wav = raw.astype(np.float32) / 32768.0 if raw.dtype == np.int16 else raw.astype(np.float32)
    else:
        wav = dsp.read_wav_16k(path)
    return dsp.ensure_comfort_floor(wav, np.random.default_rng(seed))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out")
    ap.add_argument("worker", type=int)
    ap.add_argument("n_workers", type=int)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--root", type=Path, default=ROOT, help="folder that holds the audio paths of the manifest")
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit or None][args.worker :: args.n_workers]
    engine = Gemma4AudioEngine(EngineConfig(model_path=args.model, mmproj_path=args.mmproj, n_ctx=8192, kv_q8_0=True, swa_full=True, verify_control_tokens=False))
    store, t0 = {}, time.time()
    for done, r in enumerate(rows, 1):
        rec = Recorder()
        history = [HistoryTurn(user_text=u, ai_text=a, evt_id=EVT_LISTENING) for u, a in r["history"]]
        sess = DuplexSession(engine, system_text=r["system"] or DEFAULT_TALK_PROMPT, history=history, cfg=SessionConfig(), seed=done, probe=rec)
        sess.start()
        rec.ticks.clear()
        pcm = load_pcm(args.root / r["audio"], 4000 + done)
        n = r["n_ticks"]
        pcm = np.concatenate([pcm, np.zeros(max(0, n * STEP - pcm.size), dtype=np.float32)])
        for k in range(n):
            sess.step_audio(pcm[k * STEP : (k + 1) * STEP], force_decision=ACT_LISTEN, auto=False)
        if len(rec.ticks) != n:
            raise SystemExit(f"{r['id']}: {len(rec.ticks)} ticks, expected {n}")
        store[r["id"]] = np.stack(rec.ticks)
        if done % 25 == 0:
            print(done, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(f"{args.out}_w{args.worker}.npz", **store)
    print("DONE", len(store), flush=True)


if __name__ == "__main__":
    main()
