"""｜ を補って台本 v3 を作る（PHASE2 #1: ｜ を約 6 割のターンに）。

入力: scripts_v2.jsonl と、Haiku が出した補充結果（bar_out.json: {id, turn, user_marked}）。
Haiku の出力は次で検査し、通らないものは採らない:
  - ｜ を除くと原文と完全一致（他の文字は変えていない）
  - ｜ がちょうど 1 個、文の端ではない
  - ｜ の直前が完結語尾（。？！ や です・ます・ね・よ など）ではない
使い方: python apply_bar_v3.py <bar_out.json>
"""
import json, sys, pathlib, collections
HERE = pathlib.Path(__file__).parent
END = ("。", "？", "！", "?", "!", "です", "ます", "ました", "ですか", "ますか", "ですね", "ますね", "でした", "だよ", "だね", "かな", "ね", "よ", "た", "だ")
rows = [json.loads(l) for l in open(HERE / "scripts_v2.jsonl", encoding="utf-8")]
by = {r["id"]: r for r in rows}
res = json.load(open(sys.argv[1], encoding="utf-8"))
rep = collections.Counter()
for it in res:
    r = by.get(it["id"]); t = r["turns"][it["turn"]] if r else None
    if t is None or "｜" in t["user"]:
        rep["対象外"] += 1; continue
    m = it["user_marked"]
    if m.replace("｜", "") != t["user"]:
        rep["原文不一致"] += 1; continue
    if m.count("｜") != 1:
        rep["個数不正"] += 1; continue
    k = m.index("｜")
    if k == 0 or k == len(m) - 1:
        rep["端"] += 1; continue
    before = m[:k]
    if any(before.endswith(e) for e in END):
        rep["完結語尾の後"] += 1; continue
    t["user"] = m; rep["採用"] += 1
with open(HERE / "scripts_v3.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
total = sum(len(r["turns"]) for r in rows); marked = sum("｜" in t["user"] for r in rows for t in r["turns"])
rep["｜ありの割合%"] = round(100 * marked / total, 1)
json.dump(dict(rep), open(HERE / "apply_bar_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dict(rep))
