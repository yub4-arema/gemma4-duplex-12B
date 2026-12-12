"""台本 v2 → 判定点の表（PHASE2 #4・§4.2 / §4.5）。音声はまだ作らない。

1 行 = 1 判定点。音を切る位置（heard と pause_ms）だけを決める。
- SPEAK     : 発話の全文。末尾無音 D（160〜600 ms の一様 8 割、600〜1000 ms の一様 2 割）
- LISTEN 間 : `｜` の手前まで。末尾無音 D（160〜600 ms。SPEAK と同じ分布）
- LISTEN 最中: 発話の途中（文字の途中で切る）。末尾無音 0
- YIELD     : AI の再生中のユーザーの割り込み（barge）。重なり 160〜600 ms
- LISTEN 再生中: AI の再生中の相槌（backchannel）。相槌は終わりまで。重なり 160〜600 ms
- IDLE      : 声なし。テキストなし（音は後で作る）。

配分（PLAN §4.5）: LISTEN（ユーザーの番・最中と間）35 / SPEAK 25 / YIELD 12 / LISTEN（再生中）12 / IDLE 16 %。
学習と評価は話者・話題が分かれているので、学習の点は train の会話から、評価の点は e 接頭辞の会話から取る。

使い方: python build_points_v2.py [--total 2000] → points_v2.jsonl, points_report.json
"""
import argparse, json, random, pathlib, collections

HERE = pathlib.Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--total", type=int, default=2000)
ap.add_argument("--seed", type=int, default=20261212)
ap.add_argument("--scripts", default="scripts_v3.jsonl")
args = ap.parse_args()
rng = random.Random(args.seed)

MIX = {"LISTEN_user": 0.35, "SPEAK": 0.25, "YIELD": 0.12, "LISTEN_play": 0.12, "IDLE": 0.16}
EVAL_SHARE = 0.15  # 評価に回す割合（e1 会話から）


def pause_D():
    """末尾無音の分布 D（間の LISTEN と SPEAK で共通の 160〜600 ms 帯）。"""
    return round(rng.uniform(160, 600))


def pause_speak():
    """SPEAK の末尾無音: 8 割は D、2 割は 600〜1000 ms。"""
    return pause_D() if rng.random() < 0.8 else round(rng.uniform(600, 1000))


def pause_yield():
    """YIELD の重なり（PLAN §4.2:「160〜600 ms、2 回目の判定（約 450 ms）までに YIELD できる例を主に」）。
    7 割は 160〜450 ms、3 割は 450〜600 ms（私の決め。PLAN の「主に」を数にしたもの）。"""
    return round(rng.uniform(160, 450)) if rng.random() < 0.7 else round(rng.uniform(450, 600))


def pause_head():
    """曖昧な頭（PLAN §4.2:「ちょ」のような頭は 160〜250 ms）。"""
    return round(rng.uniform(160, 250))


# 途中で切れて聞こえる文の終わり（SPEAK から外す: 言い終わっていない）
DANGLE = ("けど", "けどさ", "あとさ", "って", "ので", "んだけど", "ても", "から", "が", "て", "で", "さ", "と", "し", "えっと", "なんか")
# 完結して聞こえる終わり（間の LISTEN から外す: 言い終わって聞こえる）
COMPLETE = ("わ", "ね", "よ", "た", "だ", "ます", "です", "でした", "ました", "かな", "かも", "よね", "よな", "そう", "楽しみ", "ない", "ください", "ましょう", "う", "か", "な")

def dangling(s):
    return s.endswith(DANGLE)

def complete_gap(heard):
    return heard.rstrip("、").endswith(COMPLETE)

rows = [json.loads(l) for l in open(HERE / args.scripts, encoding="utf-8")]
cands = {k: [] for k in list(MIX) + ["LISTEN_head"]}
report_filter = collections.Counter()
HEAD_SHARE = 0.20  # LISTEN（再生中）のうち曖昧な頭の割合（私の決め。PLAN は「相槌・曖昧な頭」の合計 12% だけ）
for r in rows:
    is_eval = r["id"].startswith("e")
    for i, t in enumerate(r["turns"]):
        u = t["user"]
        base = dict(conv=r["id"], turn=i, split="eval" if is_eval else "train",
                    user_speaker=r["user_speaker"], ai_speaker=r["ai_speaker"],
                    utt=u.replace("｜", ""), ai=t["ai"])
        segs = u.split("｜")
        # 間の LISTEN: 各 ｜ の手前まで
        for k in range(1, len(segs)):
            heard = "".join(segs[:k])
            if not heard:
                continue
            if complete_gap(heard):
                report_filter["間LISTEN 完結して聞こえるので外す"] += 1; continue
            cands["LISTEN_user"].append(dict(base, action="LISTEN", kind="gap", heard=heard, pause_ms=pause_D()))
        # 最中の LISTEN: 文字の途中（末尾 1 文字は除く）
        plain = base["utt"]
        if len(plain) >= 6:
            c = rng.randint(3, len(plain) - 2)
            cands["LISTEN_user"].append(dict(base, action="LISTEN", kind="mid", heard=plain[:c], pause_ms=0))
        # SPEAK: 全文
        if dangling(plain):
            report_filter["SPEAK 途中で切れた文を外す"] += 1
        else:
            cands["SPEAK"].append(dict(base, action="SPEAK", kind="speak", heard=plain, pause_ms=pause_speak()))
        # YIELD: 割り込み（AI の再生中）
        if t.get("barge"):
            cands["YIELD"].append(dict(base, action="YIELD", kind="barge", heard=t["barge"], pause_ms=pause_yield(), utt=t["barge"]))
            # 曖昧な頭（LISTEN・再生中）: 割り込みの先頭 2 字だけ。相槌か割り込みかは次の判定で決まる
            if len(t["barge"]) >= 3:
                cands["LISTEN_head"].append(dict(base, action="LISTEN", kind="head", heard=t["barge"][:2], pause_ms=pause_head(), utt=t["barge"]))
        # LISTEN（再生中）: 相槌（相槌は終わりまで。無音は D と同じ分布）
        AIZ_NG = ("？", "?", "ください", "たい", "と思")  # 質問・意見・依頼を含む相槌は外す（PLAN §5-5）
        if t.get("backchannel") and len(t["backchannel"]) > 8:
            report_filter["相槌 8字超を外す"] += 1
        elif t.get("backchannel") and any(x in t["backchannel"] for x in AIZ_NG):
            report_filter["相槌 質問・意見を外す"] += 1
        elif t.get("backchannel"):
            cands["LISTEN_play"].append(dict(base, action="LISTEN", kind="backchannel", heard=t["backchannel"], pause_ms=pause_D(), utt=t["backchannel"]))

# IDLE は台本に文がないので、枠の数だけ空の点を作る（会話と紐付けない）
idle_n_total = round(args.total * MIX["IDLE"])

out, report = [], collections.Counter()
for k, share in MIX.items():
    n_total = idle_n_total if k == "IDLE" else round(args.total * share)
    n_eval = round(n_total * EVAL_SHARE)
    if k == "IDLE":
        for j in range(n_total):
            split = "eval" if j < n_eval else "train"
            out.append(dict(pid=f"IDLE_{split}_{j:04d}", split=split, action="IDLE", kind="idle", heard="", utt="", ai="", pause_ms=None))
        report[f"{k} 枠"] = n_total
        continue
    # LISTEN（再生中）は 相槌 と 曖昧な頭 に分けて枠を取る
    parts = [(k, n_total)]
    if k == "LISTEN_play":
        n_head = round(n_total * HEAD_SHARE)
        parts = [("LISTEN_play", n_total - n_head), ("LISTEN_head", n_head)]
    for sub, n_sub in parts:
        pool = cands[sub]
        n_ev_sub = round(n_sub * EVAL_SHARE)
        tr = [c for c in pool if c["split"] == "train"]
        ev = [c for c in pool if c["split"] == "eval"]
        pick_tr = rng.sample(tr, min(len(tr), n_sub - min(n_ev_sub, len(ev))))
        pick_ev = rng.sample(ev, min(len(ev), n_ev_sub))
        picked = pick_tr + pick_ev
        report[f"{sub} 枠"] = n_sub
        report[f"{sub} 取れた"] = len(picked)
        report[f"{sub} 不足"] = max(0, n_sub - len(picked))
        for j, c in enumerate(picked):
            c["pid"] = f"{sub}_{c['split']}_{j:04d}"
            out.append(c)

rng.shuffle(out)
with open(HERE / "points_v2.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for c in out:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
report.update(report_filter)
report["合計"] = len(out)
report["分割"] = dict(collections.Counter(c["split"] for c in out))
report["判定"] = dict(collections.Counter(c["action"] for c in out))
json.dump(report, open(HERE / "points_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(report, ensure_ascii=False, indent=1))
