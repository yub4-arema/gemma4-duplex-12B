"""Compare the two ways of asking the model where it would nod, by the rule fixed in
`docs/logs/2026-12-16-backchannel-criteria.md`, and write the labels of both.

    python select_teacher.py <data_dir>      # reads teach_w*.jsonl and free_w*.jsonl

`labels_<name>.jsonl`: {"id", "positions", "p"}; p is the share of the model's own votes for a nod.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

MARK = re.compile(r"〈[^〉]*〉")
KINDS = ("story", "feeling", "explain", "think", "flat")


def rows(paths) -> list[dict]:
    return [json.loads(line) for p in paths for line in open(p, encoding="utf-8")]


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x: np.ndarray) -> np.ndarray:
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]

    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def written(sample: str, text: str, positions: list[int]) -> np.ndarray | None:
    """Which boundaries carry a reaction in one copy of the talk; None when the copy is not faithful."""
    if MARK.sub("", sample).strip() != text:
        return None
    hit, body, last = np.zeros(len(positions)), 0, 0
    for m in MARK.finditer(sample.strip()):
        body += m.start() - last
        last = m.end()
        if 0 < body < len(text):
            hit[int(np.abs(np.array(positions) - body).argmin())] = 1
    return hit


def main() -> None:
    data = Path(sys.argv[1])
    clips = {c["id"]: c for c in rows([data / "clips.jsonl"])}
    where = {r["id"]: r["positions"] for r in rows([data / "teach_jobs.jsonl"])}
    moment = {r["id"]: np.array(r["nod"]) for r in rows(sorted(data.glob("teach_w*.jsonl")))}
    halves, label, lost = {"moment": ([], []), "written": ([], [])}, {"moment": {}, "written": {}}, 0
    for i, nod in moment.items():
        halves["moment"][0].append(nod[0]), halves["moment"][1].append(nod[1])
        label["moment"][i] = 1 / (1 + np.exp(-nod.mean(0)))
    for r in rows(sorted(data.glob("free_w*.jsonl"))):
        i = r["utt"]
        got = [written(s["text"], clips[i]["audio_text"], where[i]) for s in r["samples"]]
        a, b = ([g for g in got[k::2] if g is not None] for k in (0, 1))
        if len(a) < 2 or len(b) < 2:
            lost += 1
            continue
        halves["written"][0].append(np.mean(a, 0)), halves["written"][1].append(np.mean(b, 0))
        label["written"][i] = np.mean(a + b, 0)
    print("talks whose copies were not faithful:", lost)
    for name, lab in label.items():
        with open(data / f"labels_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for i, p in lab.items():
                f.write(json.dumps({"id": i, "positions": where[i], "p": np.round(p, 4).tolist()}) + "\n")
        by = defaultdict(list)
        for i, p in lab.items():
            by[clips[i]["kind"]].append(p)
        rate = {k: float((np.concatenate(by[k]) >= 0.5).mean()) for k in KINDS if by[k]}
        same = rank_corr(np.concatenate(halves[name][0]), np.concatenate(halves[name][1]))
        lively = min(rate["story"], rate["feeling"]) / max(rate["flat"], 1e-9)
        print(name, "talks", len(lab), "agreement %.3f" % same, "rate", {k: round(v, 3) for k, v in rate.items()},
              "lively/flat %.2f" % lively, "PASS" if same >= 0.5 and lively >= 1.5 else "FAIL", flush=True)


if __name__ == "__main__":
    main()
