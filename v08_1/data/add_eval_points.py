"""評価用の判定点を足す（PLAN §7 Gate 2「各カテゴリ 100 件以上」。2026-12-13 コーディネーターの指示）。

学習の点は変えない。足すのは評価の話者・学習に無い話題の、まだ使っていない候補（points_manifest_v12_full.jsonl。
音は points_manifest.jsonl の点と同じ回に同じ規則で作ったもの）。
不足しているのは YIELD（69 件）と再生中の LISTEN（94 件）だが、それだけ足すと検査 4（話者×判定の V ≤ 0.05）が
崩れる（0.068）。評価の話者 1 人あたりの配分を学習の実際の配分（SPEAK・間・最中 2 : YIELD・相槌 1）にそろえて、
ほかの種類も足す。quota_fill.py と同じく、SPEAK と間、YIELD と相槌（頭）は同じ話者の中で
特徴（検査 2 の 5 つ）が近い組にする。
"""
from __future__ import annotations

import collections, json, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_points as c  # noqa: E402
import lib_points_audio as lp  # noqa: E402

PER = {"SPEAK": 14, "LISTEN_gap": 14, "LISTEN_mid": 14, "YIELD": 7, "LISTEN_play": 7, "LISTEN_head": 2}  # 評価の話者 1 人あたり


def load(name):
    return [json.loads(l) for l in open(HERE / name, encoding="utf-8")]


def main():
    man = load("points_manifest.jsonl")
    full = load("points_manifest_v12_full.jsonl")
    if any(r.get("added_eval") for r in man):
        raise SystemExit("足し済み")
    train_dom = {r["domain"] for r in man if r["split"] == "train" and r["action"] != "IDLE"}
    used = {(r["conv"], r["turn"], r["kind"]) for r in man}
    cand = [r for r in full if r["split"] == "eval" and r["action"] != "IDLE"
            and r["domain"] not in train_dom and (r["conv"], r["turn"], r["kind"]) not in used]
    X = np.array([c.features(lp.read_wav_16k(HERE.parent / r["wav"])) for r in cand], float)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    z = {r["pid"]: Z[i] for i, r in enumerate(cand)}
    have = collections.Counter((r["user_speaker"], c.cls(r)) for r in man if r["split"] == "eval" and r["action"] != "IDLE")
    added, taken, short = [], set(), collections.Counter()

    def pool(s, k):
        return [r for r in cand if r["user_speaker"] == s and c.cls(r) == k and r["pid"] not in taken]

    def take(r):
        taken.add(r["pid"])
        used.add((r["conv"], r["turn"], r["kind"]))
        added.append(dict(r, added_eval=True))
        have[(r["user_speaker"], c.cls(r))] += 1

    def free(rs):
        return [r for r in rs if (r["conv"], r["turn"], r["kind"]) not in used]

    for s in sorted({r["user_speaker"] for r in man if r["split"] == "eval" and r["action"] != "IDLE"}):
        need = lambda k: PER[k] - have[(s, k)]
        for a_, bs in (("SPEAK", ("LISTEN_gap",)), ("YIELD", ("LISTEN_play", "LISTEN_head"))):
            for b_ in bs:
                while need(a_) > 0 and need(b_) > 0:
                    pa, pb = free(pool(s, a_)), free(pool(s, b_))
                    if not pa or not pb:
                        break
                    x, y = min(((x, y) for x in pa for y in pb),
                               key=lambda p: (float(np.linalg.norm(z[p[0]["pid"]] - z[p[1]["pid"]])), p[0]["pid"], p[1]["pid"]))
                    take(x); take(y)
        for k in PER:  # 組にできなかった残り
            for r in sorted(pool(s, k), key=lambda r: r["pid"]):
                if need(k) <= 0:
                    break
                if free([r]):
                    take(r)
            short[k] += max(0, need(k))
    with open(HERE / "points_manifest.jsonl", "a", encoding="utf-8", newline="\n") as f:
        for r in added:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rows = man + added
    print(json.dumps(dict(added=len(added), total=len(rows), short=dict(short),
                          eval_counts=dict(collections.Counter(c.cls(r) for r in rows if r["split"] == "eval"))), ensure_ascii=False))


if __name__ == "__main__":
    main()
