"""台本の検査（SCRIPT_SPEC.md の条件）。python check_scripts.py"""
import glob, json, re, collections, sys
bad = collections.Counter(); n = turns = 0; rows = []
NG = re.compile(r"[「」『』（）()\[\]【】※・★☆♪〜~…\*#]|[\U0001F300-\U0001FAFF]|\d{2,}-\d{2,}")
for f in sorted(glob.glob("scripts_raw/*.jsonl")):
    for i, line in enumerate(open(f, encoding="utf-8"), 1):
        try: d = json.loads(line)
        except Exception as e: bad["json"] += 1; print("JSON NG", f, i); continue
        n += 1; rows.append(d); T = d.get("turns", [])
        if not 2 <= len(T) <= 8: bad["turns数"] += 1
        for k in ("id", "domain", "user_profile", "system_text"):
            if k not in d: bad["欠け:" + k] += 1
        for t in T:
            turns += 1; u, a = t.get("user", ""), t.get("ai", "")
            if not u.replace("｜", ""): bad["空user"] += 1
            if not 3 <= len(u.replace("｜", "")) <= 80: bad["user長"] += 1
            if u.count("｜") > 2: bad["｜多"] += 1
            if u.startswith("｜") or u.endswith("｜"): bad["｜端"] += 1
            if not 30 <= len(a) <= 90: bad["ai長(30-90外)"] += 1
            if NG.search(a): bad["ai記号"] += 1
            if t.get("barge") and t.get("backchannel"): bad["barge+bc"] += 1
            if t.get("barge") and not 3 <= len(t["barge"]) <= 30: bad["barge長"] += 1
            if t.get("backchannel") and len(t["backchannel"]) > 10: bad["bc長"] += 1
print("会話", n, "ターン", turns)
print("ターン数分布", sorted(collections.Counter(len(d["turns"]) for d in rows).items()))
pt = [t for d in rows for t in d["turns"]]
print("｜あり %.0f%%  barge %.0f%%  backchannel %.0f%%" % (100*sum("｜" in t["user"] for t in pt)/len(pt), 100*sum(bool(t.get("barge")) for t in pt)/len(pt), 100*sum(bool(t.get("backchannel")) for t in pt)/len(pt)))
print("system空 %.0f%%" % (100*sum(not d["system_text"] for d in rows)/n))
al = [len(t["ai"]) for t in pt]; print("ai長 平均 %.0f 最小 %d 最大 %d" % (sum(al)/len(al), min(al), max(al)))
print("ユニーク先頭8字(user1) %d/%d" % (len({d["turns"][0]["user"][:8] for d in rows}), n))
print("NG:", dict(bad))
