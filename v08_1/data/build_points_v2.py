"""台本 → 判定点の表（PHASE2 #4・§4.2 / §4.5）。音声はまだ作らない。

1 行 = 1 判定点。音を切る位置（heard と pause_ms）だけを決める。
- SPEAK     : 発話の全文。末尾無音 D（160〜600 ms の一様 8 割、600〜1000 ms の一様 2 割）
- LISTEN 間 : `｜` の手前まで（完結して聞こえる接頭辞は使わない）。末尾無音 D
- LISTEN 最中: 発話の途中。切る位置は完結して聞こえない位置に限る（2026-12-12 夜の修正。検査 5）。
              1 つの発話から最大 MID_PER_TURN 点取る。末尾無音 0
- YIELD     : AI の再生中のユーザーの割り込み（barge）。重なり 160〜600 ms
- LISTEN 再生中: AI の再生中の相槌（backchannel）。相槌は終わりまで。重なり 160〜600 ms
- LISTEN 頭 : 曖昧な頭（割り込みの先頭 2 字）
- IDLE      : 声なし。テキストなし（音は make_points_audio で作る）。

配分（PLAN §4.5）: LISTEN（ユーザーの番・最中と間）35 / SPEAK 25 / YIELD 12 / LISTEN（再生中）12 / IDLE 16 %。
YODAS の実声（LISTEN 間）は、LISTEN（ユーザーの番）の枠の一部になる（make_points_audio.apply_yodas で足す）。
学習と評価は話者・話題が分かれているので、学習の点は train の会話から、評価の点は e 接頭辞の会話から取る。

話者の偏り（検査 4）: 各判定・各分割で、話者を順番に（ラウンドロビン）取る。話者ごとの判定の数がそろうようにする。
同じ話者に偏った枠が出ないようにするため（2026-12-12 夜。PLAN の V ≤ 0.05 のための割り当て。指標は変えていない）。

使い方: python build_points_v2.py [--total 2000] → points_v2.jsonl, points_report.json
"""
import argparse, json, random, pathlib, collections, sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from complete_rules import looks_complete  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--total", type=int, default=2000)
ap.add_argument("--seed", type=int, default=20261212)
ap.add_argument("--scripts", default="scripts_v3.jsonl")
ap.add_argument("--mid-per-turn", type=int, default=2)
ap.add_argument("--candidates-only", action="store_true")
args = ap.parse_args()
rng = random.Random(args.seed)

MIX = {"LISTEN_user": 0.35, "SPEAK": 0.25, "YIELD": 0.12, "LISTEN_play": 0.12, "IDLE": 0.16}
EVAL_SHARE = 0.30  # 評価に回す割合（e 接頭辞の会話から）。2026-12-12 夜（3）: 検査 2 の評価数を増やすため 0.15 → 0.30（私の決め）
HEAD_SHARE = 0.20  # LISTEN（再生中）のうち曖昧な頭の割合（私の決め）


def pause_D():
    return round(rng.uniform(160, 600))


def pause_speak():
    return pause_D() if rng.random() < 0.8 else round(rng.uniform(600, 1000))


def pause_yield():
    return round(rng.uniform(160, 450)) if rng.random() < 0.7 else round(rng.uniform(450, 600))


def pause_head():
    return round(rng.uniform(160, 250))


# 途中で切れて聞こえる文の終わり（SPEAK から外す）
DANGLE = ("けど", "けどさ", "あとさ", "って", "ので", "んだけど", "ても", "から", "が", "て", "で", "さ", "と", "し", "えっと", "なんか")


def dangling(s):
    return s.endswith(DANGLE)


# YODAS の実声: 完結して聞こえるものは使わない（2026-12-12 夜）
yodas_all = [json.loads(l) for l in open(HERE / "yodas_selected.jsonl", encoding="utf-8")]
yodas_clean = [r for r in yodas_all if not looks_complete(r["text"])]
n_yodas = {s: 0 for s in ("train", "eval")}  # 2026-12-12 夜（3）: YODAS は外す（オーナー決定）。LISTEN は合成の中断点で補う

rows = [json.loads(l) for l in open(HERE / args.scripts, encoding="utf-8")]
cands = {k: [] for k in ["LISTEN_user", "SPEAK", "YIELD", "LISTEN_play", "LISTEN_head"]}
report_filter = collections.Counter()
for r in rows:
    is_eval = r["id"].startswith("e")
    for i, t in enumerate(r["turns"]):
        u = t["user"]
        base = dict(conv=r["id"], turn=i, split="eval" if is_eval else "train",
                    user_speaker=r["user_speaker"], ai_speaker=r["ai_speaker"],
                    utt=u.replace("｜", ""), ai=t["ai"])
        segs = u.split("｜")
        # 間の LISTEN: 各 ｜ の手前まで（完結して聞こえるものは外す）
        for k in range(1, len(segs)):
            heard = "".join(segs[:k])
            if not heard:
                continue
            if looks_complete(heard):
                report_filter["間LISTEN 完結して聞こえるので外す"] += 1
                continue
            cands["LISTEN_user"].append(dict(base, action="LISTEN", kind="gap", heard=heard, pause_ms=pause_speak()))  # 2026-12-12 夜（3）: SPEAK と同じ 8 割 160〜600 / 2 割 600〜1000（設計レビュー 1-3）
        # 最中の LISTEN: 文字の途中。完結して聞こえない位置だけ（最大 MID_PER_TURN 点）
        plain = base["utt"]
        if len(plain) >= 6:
            got, tried, used = 0, set(), set()
            for _ in range(20):
                if got >= args.mid_per_turn:
                    break
                c = rng.randint(3, len(plain) - 2)
                if c in used:
                    continue
                used.add(c)
                if looks_complete(plain[:c]):
                    report_filter["最中LISTEN 完結して聞こえる位置を避けた"] += 1
                    continue
                cands["LISTEN_user"].append(dict(base, action="LISTEN", kind="mid", heard=plain[:c], pause_ms=0))
                got += 1
        # SPEAK: 全文
        if dangling(plain):
            report_filter["SPEAK 途中で切れた文を外す"] += 1
        else:
            cands["SPEAK"].append(dict(base, action="SPEAK", kind="speak", heard=plain, pause_ms=pause_speak()))
        # YIELD: 割り込み（AI の再生中）
        if t.get("barge"):
            cands["YIELD"].append(dict(base, action="YIELD", kind="barge", heard=t["barge"], pause_ms=pause_yield(), utt=t["barge"]))
            if len(t["barge"]) >= 3:
                cands["LISTEN_head"].append(dict(base, action="LISTEN", kind="head", heard=t["barge"][:2], pause_ms=pause_head(), utt=t["barge"]))
        # LISTEN（再生中）: 相槌
        AIZ_NG = ("？", "?", "ください", "たい", "と思")  # 質問・意見・依頼を含む相槌は外す（PLAN §5-5）
        if t.get("backchannel") and len(t["backchannel"]) > 8:
            report_filter["相槌 8字超を外す"] += 1
        elif t.get("backchannel") and any(x in t["backchannel"] for x in AIZ_NG):
            report_filter["相槌 質問・意見を外す"] += 1
        elif t.get("backchannel"):
            cands["LISTEN_play"].append(dict(base, action="LISTEN", kind="backchannel", heard=t["backchannel"], pause_ms=pause_D(), utt=t["backchannel"]))


if args.candidates_only:
    # 2026-12-12 夜（4）: 全候補を出す（選ばない）。枠の選択は quota_fill.py が、音の長さを測ったあとに行う（レビュー 1-1, 1-2）
    allc = []
    for sub in cands:
        for c in cands[sub]:
            allc.append(c)
    seen, uniq = set(), []
    for c in allc:
        key = (c["conv"], c["turn"], c["action"], c["kind"], c["heard"])
        if key in seen:
            continue
        seen.add(key); uniq.append(c)
    # 候補の上限（枠の約 1.75 倍。レビュー 1-2）。音を作る量を抑えるため、無作為に上限まで残す
    CAP = {("train", "speak"): 1100, ("train", "mid"): 900, ("train", "barge"): 500, ("train", "backchannel"): 400, ("train", "head"): 150,
           ("eval", "speak"): 450, ("eval", "mid"): 300, ("eval", "barge"): 250, ("eval", "backchannel"): 220, ("eval", "head"): 70}
    capped = []
    grp = collections.defaultdict(list)
    for c in uniq:
        grp[(c["split"], c["kind"] if c["action"] != "LISTEN" or c["kind"] not in ("gap", "mid", "backchannel", "head") else c["kind"])].append(c)
    for (split, kind), items in grp.items():
        lim = CAP.get((split, kind), None)
        if lim is None or len(items) <= lim:
            capped.extend(items)
        else:
            capped.extend(rng.sample(items, lim))
    uniq = capped
    cnt = collections.Counter()
    for c in uniq:
        key = f"{c['action']}_{c['kind']}_{c['split']}"
        c["pid"] = f"{key}_{cnt[key]:05d}"; cnt[key] += 1
    for split, n_idle in (("train", 320), ("eval", 134)):
        for j in range(n_idle):
            uniq.append(dict(pid=f"IDLE_{split}_{j:04d}", split=split, action="IDLE", kind="idle", heard="", utt="", ai="", pause_ms=None))
    with open(HERE / "points_v2.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for c in uniq:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(json.dumps(dict(candidates=len(uniq), by={"|".join(map(str, k)): v for k, v in collections.Counter((c["split"], c["action"], c.get("kind")) for c in uniq).items()}), ensure_ascii=False, default=str))
    raise SystemExit(0)


def pick_stratified(pool, n):
    """話者（user_speaker）を順番に取る。各話者から同じ数ずつ（取れるだけ）。"""
    by = collections.defaultdict(list)
    for c in pool:
        by[c["user_speaker"]].append(c)
    for v in by.values():
        rng.shuffle(v)
    spk = sorted(by)
    rng.shuffle(spk)
    out = []
    while len(out) < n and any(by[s] for s in spk):
        for s in spk:
            if by[s] and len(out) < n:
                out.append(by[s].pop())
    return out


idle_n_total = round(args.total * MIX["IDLE"])
out, report = [], collections.Counter()
for k, share in MIX.items():
    if k == "IDLE":
        n_eval = round(idle_n_total * EVAL_SHARE)
        for j in range(idle_n_total):
            split = "eval" if j < n_eval else "train"
            out.append(dict(pid=f"IDLE_{split}_{j:04d}", split=split, action="IDLE", kind="idle", heard="", utt="", ai="", pause_ms=None))
        report["IDLE 枠"] = idle_n_total
        continue
    n_total = round(args.total * share)
    parts = [(k, n_total)]
    if k == "LISTEN_play":
        n_head = round(n_total * HEAD_SHARE)
        parts = [("LISTEN_play", n_total - n_head), ("LISTEN_head", n_head)]
    if k == "LISTEN_user":
        # YODAS の分を引いた分だけ合成の LISTEN を取る（分割ごと）
        parts = []
    for sub, n_sub in parts:
        for split in ("train", "eval"):
            n_split = round(n_sub * EVAL_SHARE) if split == "eval" else n_sub - round(n_sub * EVAL_SHARE)
            pool = [c for c in cands[sub] if c["split"] == split]
            picked = pick_stratified(pool, n_split)
            report[f"{sub} {split} 枠"] = n_split
            report[f"{sub} {split} 取れた"] = len(picked)
            report[f"{sub} {split} 不足"] = max(0, n_split - len(picked))
            out.extend(picked)
    if k == "LISTEN_user":
        for split in ("train", "eval"):
            n_user_split = round(n_total * EVAL_SHARE) if split == "eval" else n_total - round(n_total * EVAL_SHARE)
            n_syn = max(0, n_user_split - n_yodas[split])
            pool = [c for c in cands["LISTEN_user"] if c["split"] == split]
            picked = pick_stratified(pool, n_syn)
            report[f"LISTEN_user 合成 {split} 枠"] = n_syn
            report[f"LISTEN_user 合成 {split} 取れた"] = len(picked)
            report[f"LISTEN_user 合成 {split} 不足"] = max(0, n_syn - len(picked))
            out.extend(picked)
        report["YODAS 完結を外した後（学習・評価）"] = n_yodas

# 同じ（会話・発話・判定・切る位置）を 1 点にまとめる（念のため）
seen, uniq = set(), []
for c in out:
    if c["action"] == "IDLE":
        uniq.append(c); continue
    key = (c["conv"], c["turn"], c["action"], c["kind"], c["heard"])
    if key in seen:
        continue
    seen.add(key); uniq.append(c)
out = uniq
# 番号を振る（pid は 種類_分割_番号）
cnt = collections.Counter()
for c in out:
    if c["action"] == "IDLE":
        continue
    key = f"{c['action']}_{c['kind']}_{c['split']}"
    c["pid"] = f"{key}_{cnt[key]:04d}"
    cnt[key] += 1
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
