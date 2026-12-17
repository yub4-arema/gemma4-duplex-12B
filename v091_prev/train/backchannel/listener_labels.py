"""Nod labels from the listeners who marked the talks (Gemini Task, `gemini_task/listener/`).

    python listener_labels.py <listener dir with first/ and second/> <data_dir>...

Writes `labels_listener.jsonl` next to each `clips.jsonl`: p is the share of listeners who reacted at a word
boundary. `val` and `test` were marked twice, so p = 0.5 there means that the two disagreed. Prints whether the
labels pass the two conditions that the model's own answers failed.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np

MARK = re.compile(r"〈[^〈〉]*〉")


def marks(paths) -> dict[str, list[int]]:
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8-sig"):
            r = json.loads(line)
            at, body, last = [], 0, 0
            for m in MARK.finditer(r["marked"]):
                body += m.start() - last
                last = m.end()
                at.append(body)
            out[r["id"]] = at
    return out


def main() -> None:
    src = Path(sys.argv[1])
    first, second = marks(sorted((src / "first").glob("reactions_*.jsonl"))), marks([src / "second" / "reactions_second.jsonl"])
    a, b, per, lost = [], [], {}, 0
    for d in map(Path, sys.argv[2:]):
        cuts = {r["key"]: r["word_cuts"] for r in map(json.loads, open(d / "align.jsonl", encoding="utf-8")) if r.get("ok")}
        rows = []
        for c in map(json.loads, open(d / "clips.jsonl", encoding="utf-8")):
            if c["source"] != "talks":
                continue
            if c["id"] not in cuts or c["script"] not in first:
                lost += 1
                continue
            where = np.array([k["chars"] for k in cuts[c["id"]] if k["chars"] < len(c["audio_text"])])
            votes = []
            for who in (first, second):
                if c["script"] in who:
                    v = np.zeros(len(where))
                    for pos in who[c["script"]]:
                        v[int(np.abs(where - pos).argmin())] = 1
                    votes.append(v)
            if len(votes) == 2:
                a.append(votes[0]), b.append(votes[1])
            per.setdefault(c["kind"], []).append(votes[0])
            rows.append({"id": c["id"], "positions": where.tolist(), "p": np.mean(votes, 0).tolist()})
        (d / "labels_listener.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    same = float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])
    rate = {k: float(np.concatenate(v).mean()) for k, v in per.items()}
    lively = min(rate["story"], rate["feeling"]) / rate["flat"]
    print("lost", lost, "| agreement %.3f" % same, "| rate", {k: round(v, 4) for k, v in rate.items()}, "| lively/flat %.2f" % lively,
          "PASS" if same >= 0.5 and lively >= 1.5 else "FAIL")


if __name__ == "__main__":
    main()
