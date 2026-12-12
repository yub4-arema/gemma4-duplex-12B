"""検査 2・3 を、話者で分けた交差検証で測る（設計レビュー 3。2026-12-12 夜（4））。

- 全点（学習と評価）を使う。話者ごとに 5 つに分け、4 つで学習・1 つで評価（AUC）。
- 話者の分け方を 10 回（繰り返し）変えて、AUC の平均を取る。判定は 0.55 以下（両側）。
- 参考: 話者の中でラベルを入れ替えた順列（50 回）の 95% 点。
- 参考: 評価分割だけで測った値（従来の値）も併記する。
- 検査 3（無音の KS）は、全点で SPEAK と 間 の末尾無音（160〜600 ms）を比べる。
使い方: python check_cv.py manifest.jsonl --audio-root . --out report.json
"""
import argparse, json, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import check_points as c
import lib_points_audio as lp


def cv_auc(X, y, groups, folds, rng):
    spk = np.unique(groups)
    rng.shuffle(spk)
    fold_of = {s: i % folds for i, s in enumerate(spk)}
    f = np.array([fold_of[g] for g in groups])
    aucs = []
    for k in range(folds):
        tr, te = f != k, f == k
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        model = c.logreg_fit(X[tr], y[tr])
        aucs.append(c.auc(model(X[te]), y[te]))
    return float(np.mean(aucs)) if aucs else float("nan")


def check_pair(rows, a, b, root, repeats=10, perms=50, seed=1):
    sel = [r for r in rows if c.cls(r) in (a, b) and r.get("wav")]
    X = np.array([c.features(lp.read_wav_16k(root / r["wav"])) for r in sel], float)
    y = np.array([1 if c.cls(r) == a else 0 for r in sel])
    g = np.array([r["user_speaker"] for r in sel])
    ev = np.array([r["split"] == "eval" for r in sel])
    rng = np.random.default_rng(seed)
    real = [cv_auc(X, y, g, 5, rng) for _ in range(repeats)]
    # 参考の順列: 話者の中でラベルを入れ替える
    null = []
    for _ in range(perms):
        yp = y.copy()
        for s in np.unique(g):
            idx = np.where(g == s)[0]
            yp[idx] = rng.permutation(yp[idx])
        null.append(cv_auc(X, yp, g, 5, rng))
    eval_only = c.auc(c.logreg_fit(X[~ev], y[~ev])(X[ev]), y[ev]) if ev.sum() > 10 and (~ev).sum() > 10 else float("nan")
    m = float(np.mean(real))
    return dict(n=int(len(y)), n_eval=int(ev.sum()), cv_auc_mean=round(m, 3), cv_auc_sd=round(float(np.std(real)), 3),
                discriminability=round(max(m, 1 - m), 3), null_p95=round(float(np.percentile(null, 95)), 3),
                eval_only_auc_reference=round(float(eval_only), 3),
                status="PASS" if max(m, 1 - m) <= 0.55 else "FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--audio-root", required=True); ap.add_argument("--out", default="cv.json")
    a = ap.parse_args()
    root = pathlib.Path(a.audio_root)
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    out = {"検査2 SPEAK vs 間": check_pair(rows, "SPEAK", "LISTEN_gap", root),
           "検査2 YIELD vs 相槌": check_pair(rows, "YIELD", "LISTEN_play", root)}
    sp = [r for r in rows if c.cls(r) == "SPEAK"]; gp = [r for r in rows if c.cls(r) == "LISTEN_gap"]
    ss = [lp.trailing_silence_ms(lp.read_wav_16k(root / r["wav"])) for r in sp if r.get("wav")]
    gg = [lp.trailing_silence_ms(lp.read_wav_16k(root / r["wav"])) for r in gp if r.get("wav")]
    ss = [v for v in ss if 160 <= v <= 600]; gg = [v for v in gg if 160 <= v <= 600]
    d, p = c.ks_2samp(np.array(ss), np.array(gg)) if len(ss) > 10 and len(gg) > 10 else (float("nan"), float("nan"))
    out["検査3 無音 KS（全点）"] = dict(D=round(float(d), 3), p=round(float(p), 3), n_speak=len(ss), n_gap=len(gg),
                                  status="PASS" if p >= 0.05 else "FAIL")
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
