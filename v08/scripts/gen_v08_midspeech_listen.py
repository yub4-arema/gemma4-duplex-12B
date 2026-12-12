"""Derive mid-speech ACT_LISTEN sessions (Plan 3.2 (1): LISTEN inside active speech, trailing silence 0ms).

Takes existing audited hesitation_listen scripts (same topics/speakers already vetted for Train/Eval
separation) and re-issues them as `midspeech_listen` sessions with pause_ms == 0 and a fresh seed.
Speakers are balanced round-robin so speaker x action stays flat.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--num-sessions", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    by_spk: dict[str, list[dict]] = defaultdict(list)
    for line in args.input_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        if s.get("category") != "hesitation_listen":
            continue
        t = s["turns"][0]
        if not t.get("user_full_text_for_slice"):
            continue
        by_spk[s["speaker_id"]].append(s)
    for v in by_spk.values():
        rng.shuffle(v)
    spks = sorted(by_spk)
    out: list[dict] = []
    i = 0
    while len(out) < args.num_sessions and any(by_spk.values()):
        spk = spks[i % len(spks)]
        i += 1
        if not by_spk[spk]:
            continue
        s = json.loads(json.dumps(by_spk[spk].pop()))
        s["session_id"] = f"v08_train_ms_{len(out):05d}"
        s["category"] = "midspeech_listen"
        s["seed"] = rng.randint(1, 2**31 - 1)
        t = s["turns"][0]
        t["timing"]["pause_ms"] = 0.0
        t["audio_path"] = None
        t["measured_audio_stats"] = {}
        out.append(s)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in out) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} sessions -> {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
