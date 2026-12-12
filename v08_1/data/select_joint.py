"""検査 2 と検査 4 を同時に満たす選び方（2026-12-12 夜（3）。オーナーの指示: 両方を満たす作り方を試す）。

考え方:
- 長さの揃え（検査 2）は、話者ごとに、長さの区間（6 ビン）の中で、両クラスの少ない方に合わせる。
  こうすると、話者ごとの件数も両クラスで同じになり、話者の偏り（検査 4）を増やさない。
- 対象のペア: SPEAK と LISTEN（間）、YIELD と LISTEN（再生中）。どちらも split（学習・評価）ごとに行う。
- LISTEN（最中・頭）は長さの揃えの対象にしない（検査 2 のペアに入らない）。話者の枠はそのまま。
- 完結して聞こえる LISTEN（間・最中・頭）は外す（complete_rules）。

入力: points_manifest_full.jsonl。出力: points_manifest.jsonl、selection_joint_report.json。
"""
import json, pathlib, random, collections, sys
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import check_points as c
from complete_rules import looks_complete

rows = [json.loads(l) for l in open(HERE / "points_manifest_full.jsonl", encoding="utf-8")]
LISTEN_INC = ("LISTEN_gap", "LISTEN_mid", "LISTEN_head")
drop = {r["pid"] for r in rows if c.cls(r) in LISTEN_INC and looks_complete(r.get("heard"))}
rows = [r for r in rows if r["pid"] not in drop]
PAIRS = [("SPEAK", "LISTEN_gap"), ("YIELD", "LISTEN_play")]
rng = random.Random(20261212)
drop_pairs = set()
report = {"dropped_complete_listen": len(drop)}
for a, b in PAIRS:
    for split in ("train", "eval"):
        A = [r for r in rows if c.cls(r) == a and r["split"] == split]
        B = [r for r in rows if c.cls(r) == b and r["split"] == split]
        if not A or not B:
            continue
        sa = np.array([r["sec"] for r in A]); sb = np.array([r["sec"] for r in B])
        edges = np.quantile(np.concatenate([sa, sb]), np.linspace(0, 1, 7))
        ia = np.clip(np.digitize(sa, edges[1:-1]), 0, 5); ib = np.clip(np.digitize(sb, edges[1:-1]), 0, 5)
        keep = set()
        spk = sorted({r["user_speaker"] for r in A + B})
        pa = np.array([r.get("pause_ms") or 0 for r in A]); pb = np.array([r.get("pause_ms") or 0 for r in B])
        for s in spk:
            # 双子のセル = 同じ話者 × 長さのビン × 末尾無音（600 ms 以下 / 超え）（設計レビュー 1-2）
            for k in range(6):
                for long_ in (False, True):
                    xa = [i for i in range(len(A)) if A[i]["user_speaker"] == s and ia[i] == k and (pa[i] > 600) == long_]
                    xb = [i for i in range(len(B)) if B[i]["user_speaker"] == s and ib[i] == k and (pb[i] > 600) == long_]
                    m = min(len(xa), len(xb))
                    if m == 0:
                        continue
                    rng.shuffle(xa); rng.shuffle(xb)
                    keep |= {("A", i) for i in xa[:m]} | {("B", i) for i in xb[:m]}
        ka = {i for t, i in keep if t == "A"}; kb = {i for t, i in keep if t == "B"}
        drop_pairs |= {A[i]["pid"] for i in range(len(A)) if i not in ka}
        drop_pairs |= {B[i]["pid"] for i in range(len(B)) if i not in kb}
        report[f"{a} vs {b} [{split}]"] = dict(kept_a=len(ka), kept_b=len(kb), total_a=len(A), total_b=len(B))
kept = [r for r in rows if r["pid"] not in drop_pairs]
with open(HERE / "points_manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
report["kept_total"] = len(kept)
report["by_split_class"] = {f"{s}:{k}": v for (s, k), v in sorted(collections.Counter((r["split"], c.cls(r)) for r in kept).items())}
(HERE / "selection_joint_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
