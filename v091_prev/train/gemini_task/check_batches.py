"""Checks across batches that `check.py`, which sees one batch, cannot make.

    python -I check_batches.py <batch dir>...      # exit code 1 when a long text is repeated

Of two scripts that share 12 characters across the splits, the one on the training side goes to
`<batch dir>/excluded.txt`, which `synth.py` skips.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

FIELDS = {"talks": ("text",), "interrupts": ("ai_text", "backchannel", "barge_in"), "short_turns": ("text",)}
N = 12


def grams(text: str) -> set[str]:
    text = re.sub(r"[、。！？\s]", "", text)
    return {text[i : i + N] for i in range(len(text) - N + 1)}


def main() -> None:
    rows = []
    for d in map(Path, sys.argv[1:]):
        for name, fields in FIELDS.items():
            for line in open(d / f"{name}.jsonl", encoding="utf-8-sig"):
                r = json.loads(line)
                rows += [(d.name, name, f, r["split"], r["id"], r[f], r) for f in fields]
    owners = defaultdict(set)
    for r in rows:
        for x in grams(r[5]):
            owners[x].add((r[3], r[4]))
    home = {r[4]: (r[0], r[3]) for r in rows}
    order = {"train": 0, "val": 1, "test": 2}
    crossing, out = set(), set()
    for v in owners.values():
        top = max(order[s] for s, _ in v)
        if min(order[s] for s, _ in v) < top:
            crossing.add(tuple(sorted(i for _, i in v)))
            out |= {i for s, i in v if order[s] < top}
    for d in map(Path, sys.argv[1:]):
        (d / "excluded.txt").write_text("".join(f"{i}\n" for i in sorted(out) if home[i][0] == d.name), encoding="utf-8", newline="\n")
    print("excluded:", sorted(out))
    shared = Counter({x: len(v) for x, v in owners.items() if len(v) > 1})
    print("scripts", len({r[4] for r in rows}), "| pairs sharing 12 characters across splits:", len(crossing), sorted(crossing)[:8])
    print("most shared 12 characters:", shared.most_common(8))
    repeated = 0
    for name in FIELDS:
        same = [(t, c) for t, c in Counter(r[5] for r in rows if r[1] == name).most_common() if c > 1]
        repeated += len(same) if name != "short_turns" else 0
        print(name, "repeated texts:", len(same), same[:8])
    print("talk openings:", Counter(re.sub(r"[、。！？]", "", r[5])[:6] for r in rows if r[1] == "talks").most_common(8))
    print("talk endings:", Counter(re.sub(r"[、。！？]", "", r[5])[-6:] for r in rows if r[1] == "talks").most_common(8))
    rng = random.Random(5)
    for d in sorted({r[0] for r in rows}):
        for name in FIELDS:
            for r in rng.sample([x for x in rows if x[0] == d and x[1] == name and x[2] != "ai_text"], 3):
                s = r[6]
                before = s.get("ai_text", "")[:40] or (s["history"][-1]["text"] if s.get("history") else "")
                print(d, name, r[2], s.get("kind") or s.get("style") or s.get("expect"), "|", before, "→", r[5])
    sys.exit(1 if repeated else 0)


if __name__ == "__main__":
    main()
