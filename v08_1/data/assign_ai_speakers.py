"""AI 側の話者を割り当てる（PLAN §4.3「AI 側も複数話者」・§4.5「学習と評価で話者を分ける」）。
- 学習の会話 → ai_tr_* のどれか（ai_tofu_v5 を含む）、評価の会話（e 接頭辞）→ ai_ev_*。
- 参照音声（商用・再配布に問題ないもの）は未確保。出どころは ai_speaker_pool.json の status に書く。
使い方: python assign_ai_speakers.py scripts_v3.jsonl scripts_v4.jsonl
"""
import json, random, sys, pathlib, collections
HERE = pathlib.Path(__file__).parent
src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(HERE / src, encoding="utf-8")]
TR = ["ai_tofu_v5"] + [f"ai_tr_{i:03d}" for i in range(1, 9)]
EV = [f"ai_ev_{i:03d}" for i in range(1, 5)]
rng = random.Random(20261213)
for r in rows:
    pool = EV if r["id"].startswith("e") else TR
    r["ai_speaker"] = rng.choice(pool)
with open(HERE / dst, "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
pool = {
    "note": "AI 側の話者プール。参照音声（voice GGUF の元）は未確保。商用・再配布に問題ないものだけを使い、出どころを source に書く。",
    "speakers": [{"speaker_id": s, "split": "train" if s in TR else "eval",
                  "source": "proprietary-self-owned（Tofu の SI。v5 Small 用 voice/tofu-v5.voice.gguf）" if s == "ai_tofu_v5" else "未確保",
                  "status": "使用可（自前）" if s == "ai_tofu_v5" else "参照音声 未確保"}
                 for s in TR + EV]}
json.dump(pool, open(HERE / "ai_speaker_pool.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(collections.Counter(r["ai_speaker"] for r in rows))
