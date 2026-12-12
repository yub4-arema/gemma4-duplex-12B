"""scripts.jsonl から自前マイク録音用の読み上げ台本を作る。
各行 = 1 発話。全文を読んでもらい、LISTEN の切り位置を「｜」で示す（実際に止まらず、最後まで普通に読んでよい）。"""
import json, sys
src, out = sys.argv[1], sys.argv[2]
rows, seen = [], set()
for line in open(src, encoding="utf-8"):
    s = json.loads(line)
    for t in s["turns"]:
        if t["event_type"] == "EVT_PLAYING":
            continue
        full = t.get("user_full_text_for_slice") or t.get("user_text")
        if not full or full in seen:
            continue
        cuts = []
        for u in s["turns"]:
            f = u.get("user_full_text_for_slice") or u.get("user_text")
            if f == full and u["action"] == "ACT_LISTEN" and u["user_text"] != full:
                cuts.append(u["user_text"])
        seen.add(full)
        marked = full
        for c in sorted(cuts, key=len)[-1:]:
            if full.startswith(c):
                marked = c + "｜" + full[len(c):]
        rows.append((s["session_id"], marked))
with open(out, "w", encoding="utf-8") as f:
    f.write("# 自前マイク録音 読み上げ台本（v0.8.1 実声アンカー）\n\n")
    f.write("- 1 行 1 テイク。普段のマイク・普段の部屋・普段の距離で、**自分の言葉づかいに直してよい**（棒読みにしない）。\n")
    f.write("- 「｜」は『ここで一度切れる想定』の位置。実際に止まらず、全文を最後まで読む（切りは後で台本から決める）。\n")
    f.write("- 同じ行を 2 回: ①言い切る ②「｜」で少し間を置く（本当に言いよどむ時の声）。\n")
    f.write("- 目標 30〜60 分。評価用に使う話者（あなた）は学習から完全に分けるか、§12-C の決定に従う。\n\n")
    for i, (sid, m) in enumerate(rows, 1):
        f.write(f"{i:03d}. {m}   <!-- {sid} -->\n")
print(len(rows), "lines ->", out)
