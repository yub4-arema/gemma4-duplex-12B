import os
"""枠の選択（2026-12-12 夜（4）。設計レビュー 1-1・1-2）。

音を作って長さを測ったあとに、話者ごとに枠（判定ごと）を埋める。
- 枠: 学習の話者 48 人、評価の話者 15 人（台本の話者。16 人の枠は不足で 15 人）。
  学習: SPEAK 500 / LISTEN 間 350 / LISTEN 最中 350 / YIELD 240 / 相槌 192 / 頭 48 / IDLE 320。
  評価: 1 人あたり SPEAK 14 / 間 9 / 最中 9 / YIELD 7 / 相槌 5 / 頭 2 / IDLE 134（全体）。
- 双子のセル: 話者ごとに、SPEAK と 間 は同じ順番のセル（声の長さ 4 ビン × 末尾無音 600 以下・超え）を回して取る。
  YIELD と 相槌 は、声の長さ 4 ビン（160〜250 / 250〜400 / 400〜600 / 600〜800 ms）× 末尾無音で同じ順番に回す。
  最中と頭は、長さのビンを回す（ペアにしない）。
- 候補が足りないセルは、同じ話者の他のセルから取る（不足は報告）。
入力: points_manifest_full.jsonl（音と長さつき、全候補）。出力: points_manifest.jsonl、quota_fill_report.json。
"""
import json, pathlib, random, collections, sys
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import check_points as c
import lib_points_audio as lp

rows = [json.loads(l) for l in open(HERE / os.environ.get("QF_INPUT", "points_manifest_full.jsonl"), encoding="utf-8")]
rng = random.Random(20261212)

TRAIN_Q = {"SPEAK": 500, "LISTEN_gap": 350, "LISTEN_mid": 350, "YIELD": 240, "LISTEN_play": 192, "LISTEN_head": 48}
EVAL_PER = {"SPEAK": 14, "LISTEN_gap": 9, "LISTEN_mid": 9, "YIELD": 7, "LISTEN_play": 5, "LISTEN_head": 2}
SPEAK_BINS = [(1.0, 1.75), (1.75, 2.5), (2.5, 3.25), (3.25, 4.0)]
BARGE_BINS = [(0.16, 0.25), (0.25, 0.40), (0.40, 0.60), (0.60, 0.80)]


def dur_bin(x, bins):
    for i, (a, b) in enumerate(bins):
        if x < b:
            return i
    return len(bins) - 1


def cell_of(r, kind):
    """セル = （長さのビン, 末尾無音 600 以下か）。"""
    bins = BARGE_BINS if kind == "yield" else SPEAK_BINS
    return (dur_bin(r["sec"], bins), (r.get("pause_ms") or 0) > 600)


def take_cells(items, q, kind):
    """items（同じ話者の候補）から q 件を、セルを順番に回して取る。取れなかった数も返す。"""
    cells = collections.defaultdict(list)
    for r in items:
        cells[cell_of(r, kind)].append(r)
    for v in cells.values():
        rng.shuffle(v)
    order = sorted(cells)
    out = []
    while len(out) < q and any(cells[k] for k in order):
        for k in order:
            if cells[k] and len(out) < q:
                out.append(cells[k].pop())
    return out, q - len(out)


def take_sequence(order_cells_items, q):
    return order_cells_items[:q]


FINE_SPEAK = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 99.0]
FINE_YIELD = [0.0, 0.6, 1.0, 1.5, 2.0, 99.0]


def fine_cell(r, edges):
    x = r["sec"]
    k = 0
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            k = i; break
    return (k, (r.get("pause_ms") or 0) > 600)


def joint_take(pa, qa, pb, qb, edges):
    """双子: 同じセル（長さ×末尾無音）で、両方に候補がある数だけ取る（2026-12-12 夜（4）。セルごとに両方の数をそろえる）。
    返り値: (A の選び, B の選び, A の不足, B の不足)。"""
    ca, cb = collections.defaultdict(list), collections.defaultdict(list)
    for r in pa:
        ca[fine_cell(r, edges)].append(r)
    for r in pb:
        cb[fine_cell(r, edges)].append(r)
    keys = sorted(set(ca) & set(cb))
    for k in keys:
        rng.shuffle(ca[k]); rng.shuffle(cb[k])
    avail = {k: min(len(ca[k]), len(cb[k])) for k in keys}
    total = min(qa, qb, sum(avail.values()))
    take = {k: 0 for k in keys}
    while sum(take.values()) < total:
        progressed = False
        for k in keys:
            if take[k] < avail[k] and sum(take.values()) < total:
                take[k] += 1; progressed = True
        if not progressed:
            break
    outa, outb = [], []
    for k in keys:
        outa += [ca[k].pop() for _ in range(take[k])]
        outb += [cb[k].pop() for _ in range(take[k])]
    return outa, outb, qa - len(outa), qb - len(outb)


FEAT = {}


def feats_of(r):
    """検査 2 の特徴（長さ、末尾無音、末尾 100 ms の音量と F0 の傾き、包絡の傾き）。点ごとに 1 回だけ測る。"""
    if r["pid"] not in FEAT:
        FEAT[r["pid"]] = np.array(c.features(lp.read_wav_16k(HERE.parent / r["wav"])), float)
    return FEAT[r["pid"]]


def matched_take(pa, qa, pb, qb):
    """双子の組: 話者の中で、特徴（5 つ）が近い組から貪欲に対にする（2026-12-12 夜（4）。分類器の手がかりを消す）。
    返り値: (A の選び, B の選び, A の不足, B の不足)。対の数は min(qa, qb) を上限にし、話者の枠の数はそろえる。"""
    if not pa or not pb:
        return [], [], qa, qb
    XA = np.array([feats_of(r) for r in pa]); XB = np.array([feats_of(r) for r in pb])
    allx = np.vstack([XA, XB]); mu = allx.mean(0); sd = allx.std(0) + 1e-9
    ZA = (XA - mu) / sd; ZB = (XB - mu) / sd
    D = np.sqrt(((ZA[:, None, :] - ZB[None, :, :]) ** 2).sum(-1))
    m = min(qa, qb, len(pa), len(pb))
    order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
    ua, ub, outa, outb = set(), set(), [], []
    for i, j in order:
        if len(outa) >= m:
            break
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); outa.append(pa[i]); outb.append(pb[j])
    return outa, outb, qa - len(outa), qb - len(outb)


picked, short = [], collections.Counter()
for split in ("train", "eval"):
    spk_all = sorted({r["user_speaker"] for r in rows if r["split"] == split and r["action"] != "IDLE"})
    if split == "train":
        quota = {k: {} for k in TRAIN_Q}
        for k, tot in TRAIN_Q.items():
            per = tot / len(spk_all)
            for i, s in enumerate(spk_all):
                quota[k][s] = int(per) + (1 if i < round((per - int(per)) * len(spk_all)) else 0)
    else:
        quota = {k: {s: v for s in spk_all} for k, v in EVAL_PER.items()}
    for s in spk_all:
        def pool(action_cls):
            return [r for r in rows if r["split"] == split and r["user_speaker"] == s and c.cls(r) == action_cls]
        # 双子: SPEAK と 間（同じ順番のセル）
        for kind_pair in (("SPEAK", "LISTEN_gap", "speak"), ):
            a, b, kind = kind_pair
            pa, pb = pool(a), pool(b)
            qa, qb = quota[a].get(s, 0), quota[b].get(s, 0)
            ga, gb, sa, sb = matched_take(pa, qa, pb, qb)
            picked += ga + gb; short[f"{split} {a}"] += sa; short[f"{split} {b}"] += sb
        # 双子: YIELD と 相槌
        py, pp = pool("YIELD"), pool("LISTEN_play")
        gy, gp, sy, sp_ = matched_take(py, quota["YIELD"].get(s, 0), pp, quota["LISTEN_play"].get(s, 0))
        picked += gy + gp; short[f"{split} YIELD"] += sy; short[f"{split} LISTEN_play"] += sp_
        # 最中・頭（ペアにしない。長さのビンを回す）
        pm, ph = pool("LISTEN_mid"), pool("LISTEN_head")
        gm, sm = take_cells(pm, quota["LISTEN_mid"].get(s, 0), "speak")
        gh, sh = take_cells(ph, quota["LISTEN_head"].get(s, 0), "yield")
        picked += gm + gh; short[f"{split} LISTEN_mid"] += sm; short[f"{split} LISTEN_head"] += sh
    picked += [r for r in rows if r["split"] == split and r["action"] == "IDLE"][: (320 if split == "train" else 134)]

# 学習と評価の話題は分ける（PLAN §5-4）。評価の点で、学習と同じ話題（domain）のものは外す
train_dom = {r["domain"] for r in picked if r["split"] == "train" and r["action"] != "IDLE"}
picked = [r for r in picked if not (r["split"] == "eval" and r["domain"] in train_dom)]
kept = picked
with open(HERE / "points_manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
rep = dict(kept_total=len(kept), shortfall=dict(short),
           by_split_class={f"{s}:{k}": v for (s, k), v in sorted(collections.Counter((r["split"], c.cls(r)) for r in kept).items())})
(HERE / "quota_fill_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=1))
