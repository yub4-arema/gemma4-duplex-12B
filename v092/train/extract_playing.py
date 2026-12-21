"""Runtime-aligned feature extraction for v0.9.1 PLAYING head."""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_candidate import _prime_session
from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, AUDIO_FRAME_SAMPLES, EVT_PLAYING, STEP_FRAMES
from tofu_duplex.session import SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES


class PlayingRecorder:
    embedding_dim = 3840

    def __init__(self) -> None:
        self.cur_mean: list[np.ndarray] = []
        self.cur_last: list[np.ndarray] = []

    def reset_state(self, state_name: str | None = None) -> None:
        if state_name is None or state_name == "playing":
            self.cur_mean = []
            self.cur_last = []

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        if state_name == "playing":
            e = np.asarray(emb_frames, dtype=np.float32)
            self.cur_mean.append(e.mean(0).astype(np.float16))
            self.cur_last.append(e[-1].astype(np.float16))
        return {ACT_IDLE: 0.0, ACT_LISTEN: 0.0, ACT_SPEAK: 0.0, ACT_YIELD: 0.0}


def _clip_gain(rng: np.random.Generator, gain_min: float | None, gain_max: float | None) -> float | None:
    if gain_min is None or gain_max is None:
        return None
    return float(rng.uniform(gain_min, gain_max))


def extract_one(
    engine: Gemma4AudioEngine,
    rec_row: dict[str, Any],
    audio_root: Path,
    seed: int,
    system_text: str | None,
    prompt_id: int | None,
    gain_db: float | None,
    source: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    rng = np.random.default_rng(seed)
    pcm = dsp.read_wav_16k(audio_root / str(rec_row["audio_path"]))
    if gain_db is not None:
        pcm = pcm * np.float32(10.0 ** (gain_db / 20.0))
    pcm = dsp.ensure_comfort_floor(pcm, rng)
    n_ticks = max(1, (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES)
    if pcm.size < n_ticks * STEP_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])

    recorder = PlayingRecorder()
    sess = _prime_session(
        engine,
        system_text if system_text is not None else rec_row.get("system_text") or "",
        rec_row.get("history") or [],
        audio_root,
        True,
        SessionConfig(),
        seed,
        probe=recorder,
    )
    for t in range(n_ticks):
        sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_LISTEN, auto=False)
    if not recorder.cur_mean:
        return None
    mean6 = np.stack(recorder.cur_mean, axis=0).astype(np.float16)
    last1 = np.stack(recorder.cur_last, axis=0).astype(np.float16)
    T = int(mean6.shape[0])
    t_ms = ((np.arange(T, dtype=np.float32) + 1.0) * 240.0).astype(np.float32)
    meta = rec_row.get("meta") or {}
    spans = meta.get("spans")
    lead_in = meta.get("lead_in_ms")
    if lead_in is None and spans:
        lead_in = float(spans[0][0])
    info = {
        "id": str(rec_row.get("id", "")),
        "category": str(rec_row.get("category", "")),
        "subtype": str(rec_row.get("subtype", "")),
        "speaker": str(rec_row.get("speaker") or meta.get("speaker") or "unknown"),
        "start_tick": 0,
        "end_tick": T - 1,
        "lead_in_ms": None if lead_in is None else round(float(lead_in), 1),
        "speech_dur_ms": meta.get("speech_dur_ms"),
        "total_ms": meta.get("total_ms"),
        "measured_pause_ms": meta.get("measured_pause_ms"),
        "spans": spans,
        "prompt_id": prompt_id,
        "gain_db": gain_db,
        "source": source,
    }
    return mean6, last1, t_ms, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--audio-root", type=Path, default=Path("v09"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--prompts-json", type=Path, default=None)
    ap.add_argument("--prompt-split", choices=["train", "val"], default="train")
    ap.add_argument("--subtypes", default="")
    ap.add_argument("--gain-db-min", type=float, default=None)
    ap.add_argument("--gain-db-max", type=float, default=None)
    ap.add_argument("--exclude-idle", action="store_true")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--source", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows = [json.loads(x) for x in args.dataset.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if int(r.get("evt_id", -1)) == EVT_PLAYING]
    if args.exclude_idle:
        rows = [r for r in rows if str(r.get("category", "")) != "idle"]
    if args.subtypes:
        keep = {x.strip() for x in args.subtypes.split(",") if x.strip()}
        rows = [r for r in rows if str(r.get("subtype", "")) in keep]
    if args.max_clips > 0 and len(rows) > args.max_clips:
        order = np.random.default_rng(202602).permutation(len(rows))
        rows = [rows[int(i)] for i in sorted(order[: args.max_clips])]
    rows = rows[args.shard_id :: args.num_shards]

    prompts = None
    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))[args.prompt_split]
        if not prompts:
            raise ValueError(f"No prompts for split {args.prompt_split!r}")

    engine = Gemma4AudioEngine(
        EngineConfig(model_path=args.model, mmproj_path=args.mmproj, require_patched_tokens=False, verify_control_tokens=False)
    )
    source = args.source or args.dataset.stem
    arrays: dict[str, Any] = {}
    metas: dict[str, Any] = {}
    for idx, row in enumerate(rows):
        cid = str(row["id"])
        pid = zlib.crc32(cid.encode("utf-8")) % len(prompts) if prompts is not None else None
        selected_system_text = prompts[pid] if prompts is not None else None
        clip_rng = np.random.default_rng(zlib.crc32((source + ":" + cid).encode("utf-8")) ^ 0x5EED)
        gain_db = _clip_gain(clip_rng, args.gain_db_min, args.gain_db_max)
        res = extract_one(
            engine,
            row,
            args.audio_root,
            seed=10000 + args.shard_id * 100000 + idx,
            system_text=selected_system_text,
            prompt_id=pid,
            gain_db=gain_db,
            source=source,
        )
        if res is None:
            continue
        mean6, last1, t_ms, info = res
        arrays[f"{cid}__mean6"] = mean6
        arrays[f"{cid}__last1"] = last1
        arrays[f"{cid}__t_ms"] = t_ms
        meta_json = json.dumps(info, ensure_ascii=False)
        arrays[f"{cid}__clip_meta_json"] = meta_json
        metas[cid] = info
        if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
            print(f"[s{args.shard_id} {idx + 1}/{len(rows)}] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.dataset.stem if args.num_shards == 1 else f"{args.dataset.stem}_shard_w{args.shard_id}"
    out_npz = args.out_dir / f"{stem}.npz"
    np.savez(out_npz, **arrays)
    out_npz.with_suffix(".meta.json").write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(metas)} clips to {out_npz} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
