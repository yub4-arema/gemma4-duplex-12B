"""Hidden-state features of every 240 ms tick of the manifest clips, through the real `DuplexSession`.

    python extract.py <manifest.jsonl> <out_prefix> <worker> <n_workers> --model M --mmproj P [--limit N]

The session is the product's (the same KV layout, system prompt, comfort floor). A recording probe stands in for the
head: it keeps what the head would read, `pool6_mean_last` = [mean of the tick's frames, last frame], as float16.
Decisions are forced to LISTEN so that the clip is heard to its end. Output: <out_prefix>_w<worker>.npz, id -> [ticks, 7680].
`--state gap`: the history turns are laid out and `enter_gap()` is called before the clip (a reply that finished playing; the clip is the room
and then, maybe, the user starting to talk). The gap head's tick is recorded.
`--state playing` (G7): the session is put into the playing state first (the history turns are laid out as the runtime does,
the last AI turn is the reply being played, as `scripts/rail_run.py prime_eval` does), then the clip is the user's microphone.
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
from tofu_duplex.protocol import ACT_CONTINUE, ACT_IDLE, ACT_INITIATE, ACT_LISTEN, ACT_WAIT, ACT_SPEAK, ACT_YIELD, AUDIO_FRAME_SAMPLES, EVT_LISTENING, HistoryTurn  # noqa: E402
from tofu_duplex.protocol import DEFAULT_TALK_PROMPT  # noqa: E402
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

STEP = 3840


class Recorder:
    """Stands in for the probe: keeps the pooled features of each tick."""

    embedding_dim = 3840

    def __init__(self, state: str = "listening") -> None:
        self.ticks: list[np.ndarray] = []
        self.state = state  # only the head of this state is recorded (the session also reads the gap head after speech was heard)

    def reset_state(self, state_name: str | None = None) -> None:
        pass

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        e = np.asarray(emb_frames, dtype=np.float32)
        if state_name == self.state:
            self.ticks.append(np.concatenate([e.mean(0), e[-1]]).astype(np.float16))
        return {ACT_IDLE: 0.0, ACT_LISTEN: 0.0, ACT_SPEAK: 0.0, ACT_YIELD: 0.0, ACT_WAIT: 0.0, ACT_INITIATE: -9.0, ACT_CONTINUE: -9.0}  # the gap's keys too (`--state gap`)


def load_pcm(path: Path, seed: int) -> np.ndarray:
    if path.suffix == ".npy":
        raw = np.load(path)
        wav = raw.astype(np.float32) / 32768.0 if raw.dtype == np.int16 else raw.astype(np.float32)
    else:
        wav = dsp.read_wav_16k(path)
    return dsp.ensure_comfort_floor(wav, np.random.default_rng(seed))


def commit_text_turn(sess: DuplexSession, user_text: str, ai_text: str, playing: bool) -> None:
    """Bring a text turn into the KV the way the runtime lays it out (a closed span, then the playback of the reply)."""
    silence = dsp.ensure_comfort_floor(np.zeros(STEP, dtype=np.float32), np.random.default_rng(1))
    sess.step_audio(silence, force_decision=ACT_SPEAK)
    sess.enter_playing(user_turn_text=user_text, user_audio_n_tokens=None, ai_text=ai_text)
    if not playing:
        sess.transition_playing_to_listening(spoken_prefix=ai_text, triggered_by_yield=False)


def prime_playing(engine, rec_row: dict, rec: Recorder, seed: int, root: Path) -> DuplexSession:
    """A session in the playing state at the start of a clip. Same layout as rail_run.prime_eval(playing=True)."""
    hist = rec_row["history"]
    turns = [
        HistoryTurn(user_text=h.get("user_text"), user_audio_n_tokens=h.get("user_audio_n_tokens"), user_audio_path=h.get("user_audio_path"),
                    ai_text=h.get("ai_text") or "", evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING)
        for h in hist
    ]
    system = rec_row["system"] or DEFAULT_TALK_PROMPT
    if not turns:
        sess = DuplexSession(engine, system_text=system, history=[], cfg=SessionConfig(), seed=seed, probe=rec)
        sess.start(playing=True)
        return sess
    live_from = min(next((i for i, t in enumerate(turns) if t.user_text is None), len(turns)), len(turns) - 1)
    sess = DuplexSession(engine, system_text=system, history=turns[:live_from], cfg=SessionConfig(), seed=seed, probe=rec)
    sess.start()
    for i in range(live_from, len(turns)):
        turn = turns[i]
        if turn.user_text is None:
            pcm = load_pcm(root / "v09" / turn.user_audio_path, seed + i)
            pcm = np.concatenate([pcm, np.zeros((-pcm.size) % AUDIO_FRAME_SAMPLES, dtype=np.float32)])
            cut = pcm.size - (max(1, sess.cfg.speak_confirm_ticks) - 1) * AUDIO_FRAME_SAMPLES
            res = None
            for ch in (pcm[:cut], *pcm[cut:].reshape(-1, AUDIO_FRAME_SAMPLES)):
                res = sess.step_audio(ch, force_decision=ACT_SPEAK)
            sess.enter_playing(None, res.audio_tokens_in_turn, turn.ai_text)
        else:
            commit_text_turn(sess, turn.user_text, turn.ai_text, playing=True)
        if i != len(turns) - 1:
            sess.transition_playing_to_listening(spoken_prefix=turn.ai_text, triggered_by_yield=False)
    return sess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out")
    ap.add_argument("worker", type=int)
    ap.add_argument("n_workers", type=int)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--state", choices=["listening", "playing", "gap"], default="listening", help="the state the session is in while the clip is heard (G7: playing)")
    ap.add_argument("--root", type=Path, default=ROOT, help="folder that holds the audio paths of the manifest")
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit or None][args.worker :: args.n_workers]
    engine = Gemma4AudioEngine(EngineConfig(model_path=args.model, mmproj_path=args.mmproj, n_ctx=8192, kv_q8_0=True, swa_full=True, verify_control_tokens=False))
    store, t0 = {}, time.time()
    for done, r in enumerate(rows, 1):
        rec = Recorder(args.state)
        if args.state == "playing":
            sess = prime_playing(engine, r, rec, done, args.root)
        else:
            history = [HistoryTurn(user_text=u, ai_text=a, evt_id=EVT_LISTENING) for u, a in r["history"]]
            sess = DuplexSession(engine, system_text=r["system"] or DEFAULT_TALK_PROMPT, history=history, cfg=SessionConfig(), seed=done, probe=rec)
            sess.start()
            if args.state == "gap":
                sess.enter_gap()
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
