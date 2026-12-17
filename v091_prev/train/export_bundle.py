"""Build the v0.9.1 probe bundle from the two heads that `val` chose.

LISTENING is the result `listen_talks_train.py --bar` picked: v0.9.0's unused candidate A, taught on long talks that a
finished sentence is not a finished turn. PLAYING is `warm_late2` of `play_probe_train.py`. NOD, if given, is the
`nod.pt` of `backchannel/train_nod.py`.

    python v091/train/export_bundle.py <play_probe_dir> <listen_talks_dir> <out_dir> [<nod.pt>]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from tofu_duplex.probe import export_torch_probe_to_npz  # noqa: E402

def main() -> None:
    play_dir, listen_dir, out = map(Path, sys.argv[1:4])
    bias = json.loads((play_dir / "results.json").read_text(encoding="utf-8"))["warm_late2"]["bias"]
    picked = json.loads((listen_dir / "picked.json").read_text(encoding="utf-8"))
    hear = picked["bias"]
    listen = torch.load(listen_dir / f"{picked['result']}.pt", map_location="cpu", weights_only=True)
    play = torch.load(play_dir / "warm_late2.pt", map_location="cpu", weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    members, tau = {"listen": listen, "play": play}, None
    if len(sys.argv) > 4:
        nod = torch.load(sys.argv[4], map_location="cpu", weights_only=True)
        tau = float(nod["tau"])
        names = {"out.weight": "head.1.weight", "out.bias": "head.1.bias"}  # the runtime's name for the last layer
        members["nod"] = [
            {"cfg": m["cfg"], "state": {names.get(k, k): v for k, v in st.items()}}
            for m, st in zip(listen, nod["states"], strict=True)
        ]
    torch.save(members, out / "members.pt")
    export_torch_probe_to_npz(
        out / "members.pt",
        out,
        listening_bias={"ACT_IDLE": hear[0], "ACT_LISTEN": 0.0, "ACT_SPEAK": hear[1]},
        playing_bias={"ACT_IDLE": bias[0], "ACT_LISTEN": 0.0, "ACT_YIELD": bias[1]},
        logit_ema_alpha_listening=0.7,
        logit_ema_alpha_playing=1.0,
        hysteresis={"onset_confirm_ticks": 1, "speak_confirm_ticks": 1, "yield_confirm_ticks": 1},
        feature_mode="pool6_mean_last",
        nod_threshold=tau,
    )


if __name__ == "__main__":
    main()
