"""Hidden states of every 240 ms tick of the synthesised clips, through the real `DuplexSession`.

Runs on gpu02 when AUTON_BASE names the working directory there, otherwise on this machine's GPU.

Same inputs as v0.9.0's features: the recorder stands in for the probe, so the KV layout is the product's.
`interrupts` are heard while the reply plays, the rest while listening.

    python extract.py <data_dir> <out_prefix> <worker> <nworkers>
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if "AUTON_BASE" in os.environ:
    sys.path.insert(0, os.path.join(os.environ["AUTON_BASE"], "scripts"))
    from inner import make_engine  # noqa: E402
else:
    V091 = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(V091 / "src"), str(V091 / "scripts")]
    import eval_gates as gates  # noqa: E402
    from tofu_duplex.llama_engine import Gemma4AudioEngine  # noqa: E402

    def make_engine() -> Gemma4AudioEngine:
        bundle = str(V091 / "work" / "probe_bundles" / "v091a")
        return Gemma4AudioEngine(gates._option_c_engine_config(gates.parse_args(["--mode", "gate2", "--probe-dir", bundle])))

from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, EVT_LISTENING, HistoryTurn  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

STEP = 3840


class Recorder:
    embedding_dim = 3840

    def __init__(self) -> None:
        self.ticks: list[np.ndarray] = []

    def reset_state(self, state_name: str | None = None) -> None:
        pass

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        e = np.asarray(emb_frames, dtype=np.float32)
        self.ticks.append(np.concatenate([e.mean(0), e[-1]]).astype(np.float16))
        return {ACT_IDLE: 0.0, ACT_LISTEN: 0.0, ACT_SPEAK: 0.0, ACT_YIELD: 0.0}


def pairs(clip: dict) -> list[tuple[str, str]]:
    """(user, model) turns. A model turn that nobody asked for follows the script's topic."""
    out, said = [], ""
    for turn in clip.get("history", []):
        if turn["role"] == "user":
            said = turn["text"]
        else:
            out.append((said or clip["topic"], turn["text"]))
            said = ""
    return out


def main() -> None:
    data, out, worker, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    clips = [json.loads(line) for line in open(data / "clips.jsonl", encoding="utf-8")][worker::n]
    system = (data / "system.txt").read_text(encoding="utf-8")
    engine, store, t0 = make_engine(), {}, time.time()
    for done, clip in enumerate(clips, 1):
        probe = Recorder()
        playing = clip["source"] == "interrupts"
        turns = pairs(clip) + ([(clip["topic"], clip["ai_text"])] if playing else [])
        history = [HistoryTurn(user_text=u, ai_text=m, evt_id=EVT_LISTENING) for u, m in turns]
        sess = DuplexSession(engine=engine, system_text=system, history=history, cfg=SessionConfig(), seed=done, probe=probe)
        sess.start(playing=playing)
        probe.ticks.clear()
        pcm = np.load(data / clip["audio"]).astype(np.float32) / 32767.0
        for k in range(clip["n_chunks"]):
            sess.step_audio(pcm[k * STEP : (k + 1) * STEP], force_decision=ACT_LISTEN, auto=False)
        assert len(probe.ticks) == clip["n_chunks"], (clip["id"], len(probe.ticks), clip["n_chunks"])
        store[clip["id"]] = np.stack(probe.ticks)
        if done % 20 == 0:
            print(done, len(clips), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(f"{out}_w{worker}.npz", **store)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
