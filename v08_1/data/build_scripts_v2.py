"""台本 v1 → v2（PHASE2 #1・#2・比率の調整）。

- system_text の空を約 2 割に戻す（空の 41 件に Haiku が書いた文を入れる: system_fill_v1.json）
- 相槌（backchannel）を約 3 割のターンにする（超過分を無作為に外す）
- `｜` が完結した文の直後に入っている分（。？！ や です・ます・ですか などの後）を外す
- 話者を割り当てる: 学習の会話は spk_tr_*、評価（e 接頭辞）は spk_ev_*（v08/configs/speaker_pool_v08.yaml と同じ ID）。
  AI 側は ai_tofu_v5 の 1 人だけ（プールに AI 話者は 1 人しかない）。

使い方: python build_scripts_v2.py  （入力 scripts_v1.jsonl、system_fill_v1.json。出力 scripts_v2.jsonl と build_report.json）
"""
import json, random, re, collections, pathlib

HERE = pathlib.Path(__file__).parent
rows = [json.loads(l) for l in open(HERE / "scripts_v1.jsonl", encoding="utf-8")]
fill = {f["id"]: f["system_text"] for f in json.load(open(HERE / "system_fill_v1.json", encoding="utf-8"))}
rng = random.Random(20261212)
report = collections.Counter()

# 1. system_text
for r in rows:
    if r["id"] in fill and not r["system_text"]:
        r["system_text"] = fill[r["id"]]; report["system補充"] += 1
n = len(rows)
report["system空 後"] = sum(not r["system_text"] for r in rows)

# 2. 相槌を約 3 割のターンに
turns = [t for r in rows for t in r["turns"]]
bc = [t for t in turns if t.get("backchannel")]
target = round(0.30 * len(turns))
excess = len(bc) - target
for t in rng.sample(bc, max(0, excess)):
    t["backchannel"] = None
report["相槌 外した"] = max(0, excess)
report["相槌 後の割合"] = round(100 * sum(bool(t.get("backchannel")) for t in turns) / len(turns), 1)

# 3. 完結した文の直後の ｜ を外す
END = re.compile(r"(？|\?|！|!|。|ですか|ますか|ですね|ますね|でした|ました|です|ます)｜")
for t in turns:
    if "｜" in t["user"] and END.search(t["user"]):
        t["user"] = END.sub(lambda m: m.group(1), t["user"]); report["｜ 完結後を外す"] += 1
    # 先頭・末尾の ｜ は既に 0 件のはずだが念のため
    t["user"] = t["user"].strip("｜")

# 4. 話者割り当て（学習と評価で別の ID）
tr_ids = [f"spk_tr_{i:03d}" for i in range(1, 49)]
ev_ids = [f"spk_ev_{i:03d}" for i in range(1, 17)]
for r in rows:
    pool = ev_ids if r["id"].startswith("e") else tr_ids
    r["user_speaker"] = rng.choice(pool)
    r["ai_speaker"] = "ai_tofu_v5"
    r["split"] = "eval" if r["id"].startswith("e") else "train"

with open(HERE / "scripts_v2.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(dict(report), open(HERE / "build_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dict(report), "会話", n, "ターン", len(turns))
