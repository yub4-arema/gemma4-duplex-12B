"""検査 2 のための選び直し（データ側。PLAN の数字は変えない）。

SPEAK と LISTEN（間）は、発話長（sec）の分布が揃うように、同じ発話長の区間から同数を選ぶ。
LISTEN 間の prefix（｜の手前まで）は、SPEAK の全文より短くなりやすく、長さだけで答えが分かってしまうため。
ビンは発話長の四分位・六分位（両クラスをまとめて決める）、各ビンで両クラスの少ない方に合わせる（私の決め）。
入力: points_manifest_full.jsonl（全点）。出力: points_manifest.jsonl（使う点）、selection_report.json。
"""
import json, pathlib, random, collections
import numpy as np
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import check_points as c

HERE = pathlib.Path(__file__).parent
rows = [json.loads(l) for l in open(HERE / "points_manifest_full.jsonl", encoding="utf-8")]
PAIRS = [("SPEAK", "LISTEN_gap"), ("YIELD", "LISTEN_play")]
# 完結 LISTEN の除外（検査 5、PLAN §5: 完結 LISTEN ≤3%）。LISTEN（間・最中・頭）の heard が
# 文末記号、または文を閉じる語尾で終わるものは、聞き手の途中でなくなるので使わない。
COMPLETE_END = ("。", "！", "？", "!", "?", "w", "W", "…", "ー", "〜", "～", "」", "♪", "♫", "』")
COMPLETE_TAIL = ("わ", "ね", "よ", "た", "だ", "ます", "です", "でした", "ました", "かな", "かも",
                 "よね", "よな", "そう", "楽しみ", "ない", "ください", "ましょう", "う", "か", "な", "さ", "ぞ", "ぜ", "や",
                 "ねん", "やねん", "ん", "ええ", "いい", "ありがと", "ありがとう", "ありがとね", "よ", "ね", "な", "わ", "ぞ", "た", "る", "ます", "した", "でした")
LISTEN_NEEDS_INCOMPLETE = ("LISTEN_gap", "LISTEN_mid", "LISTEN_head")


def looks_complete(text):
    t = (text or "").rstrip()
    return t.endswith(COMPLETE_END) or t.endswith(COMPLETE_TAIL)


drop_complete = set()
for r in rows:
    if c.cls(r) in LISTEN_NEEDS_INCOMPLETE and looks_complete(r.get("heard")):
        drop_complete.add(r["pid"])
rows = [r for r in rows if r["pid"] not in drop_complete]
drop = set(drop_complete)
report = {"dropped_complete_listen": len(drop_complete)}
# 長さの揃えは split ごとに行う（学習と評価で別々に揃える。プールして揃えると評価側がずれる）。
for a, b, split in [(a, b, sp) for a, b in PAIRS for sp in ("train", "eval")]:
    A = [r for r in rows if c.cls(r) == a and r["split"] == split]
    B = [r for r in rows if c.cls(r) == b and r["split"] == split]
    sa = np.array([r["sec"] for r in A]); sb = np.array([r["sec"] for r in B])
    edges = np.quantile(np.concatenate([sa, sb]), np.linspace(0, 1, 7))
    ia = np.clip(np.digitize(sa, edges[1:-1]), 0, 5); ib = np.clip(np.digitize(sb, edges[1:-1]), 0, 5)
    rng = random.Random(20261212)
    keep_a, keep_b = [], []
    for k in range(6):
        xa = [i for i in range(len(A)) if ia[i] == k]; xb = [i for i in range(len(B)) if ib[i] == k]
        m = min(len(xa), len(xb))
        keep_a += rng.sample(xa, m); keep_b += rng.sample(xb, m)
    ka = set(keep_a); kb = set(keep_b)
    drop |= {A[i]["pid"] for i in range(len(A)) if i not in ka}
    drop |= {B[i]["pid"] for i in range(len(B)) if i not in kb}
    report[f"{a} vs {b} [{split}]"] = dict(edges=[round(float(e), 3) for e in edges], kept_a=len(ka), kept_b=len(kb),
                                 total_a=len(A), total_b=len(B))
kept = [r for r in rows if r["pid"] not in drop]
with open(HERE / "points_manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
cnt = collections.Counter((r["split"], c.cls(r)) for r in kept)
report["kept_total"] = len(kept)
report["dropped_total"] = len(drop)
report["by_split_class"] = {f"{s}:{k}": v for (s, k), v in sorted(cnt.items())}
(HERE / "selection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
