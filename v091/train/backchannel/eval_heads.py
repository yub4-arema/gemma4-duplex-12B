"""What a probe bundle does with the new clips, by the session's own rules. `test` is left unread unless named.

    python eval_heads.py <bundle_dir> <splits: train,val> <data_dir>...
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tofu_duplex.probe import LISTENING, PLAYING, OptionCProbe  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD  # noqa: E402

TICK = 240.0


def first_fire(probe: OptionCProbe, state: str, x: np.ndarray) -> float | None:
    """End (ms) of the tick that starts a reply or stops one."""
    play = state == PLAYING
    bias, alpha = (probe.playing_bias, probe.logit_ema_alpha_playing) if play else (probe.listening_bias, probe.logit_ema_alpha_listening)
    go, z, heard = ACT_YIELD if play else ACT_SPEAK, None, False
    probe.reset_state()
    for k, row in enumerate(x.astype(np.float32)):
        # `pool6_mean_last` of six frames: five equal frames and the last one give the stored mean back.
        mean, last = row[:3840], row[3840:]
        s = probe.step(state, np.stack([(6 * mean - last) / 5] * 5 + [last]))
        z = s if z is None else {a: alpha * s[a] + (1 - alpha) * z[a] for a in s}
        act = max(z, key=lambda a: z[a] + bias.get(a, 0.0))
        if act == go:
            return (k + 1) * TICK
        if not play:
            heard |= act == ACT_LISTEN
            if act == ACT_IDLE and not heard:
                z = None
                probe.reset_state()
    return None


def main() -> None:
    probe, splits = OptionCProbe(sys.argv[1]), sys.argv[2].split(",")
    got: dict[str, list] = defaultdict(list)
    detail = []
    for d in map(Path, sys.argv[3:]):
        feats = {}
        for p in sorted(d.glob("feats_w*.npz")):
            with np.load(p) as z:
                feats |= {k: z[k] for k in z.files}
        for line in open(d / "clips.jsonl", encoding="utf-8"):
            c = json.loads(line)
            if c["split"] not in splits:
                continue
            group = c["field"] if c["source"] == "interrupts" else c["kind"] if c["source"] == "talks" else f"short_{c['expect']}"
            if c.get("field") == "barge_in":
                group += "_" + c["style"]
            at = first_fire(probe, PLAYING if c["source"] == "interrupts" else LISTENING, feats[c["id"]])
            start, end = c["lead_ms"], c["lead_ms"] + c["speech_ms"]
            got[group].append((at, start, end, c["n_chunks"] * TICK))
            detail.append({"id": c["id"], "group": group, "fire": at, "start": start, "end": end, "text": c.get("audio_text", "")})
    for g, v in sorted(got.items()):
        fire = [a for a, *_ in v if a is not None]
        late = [a - s for a, s, *_ in v if a is not None]
        early = sum(a is not None and a < e for a, _, e, _ in v)
        print(f"{g:24s} n={len(v):3d} fired={len(fire):3d} before_end={early:3d} from_start_ms={np.median(late) if late else -1:.0f}"
              f" from_end_ms={np.median([a - e for a, _, e, _ in v if a is not None]) if fire else -1:.0f}")
    (Path(sys.argv[3]) / f"heads_{Path(sys.argv[1]).name}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
