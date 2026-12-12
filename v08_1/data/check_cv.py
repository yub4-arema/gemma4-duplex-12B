"""検査 2・3 の実装（2026-12-12 夜（5）。Opus レビュー 4 と 5 に沿う）。

公式（PLAN の範囲）:
- 検査 2: 話者で分けた交差検証（5 分割 × 10 回）。分類器は線形（ロジスティック）。手がかりは PLAN の 5 特徴
  （長さ・末尾無音・末尾 100 ms の音量・F0 の傾き・包絡の傾き）。値は max(AUC, 1−AUC)（正の値）。判定は ≤ 0.55。
  SPEAK vs 間、YIELD vs 再生中 LISTEN（相槌と曖昧な頭）。
- 検査 3: 無音（SPEAK と 間）。測り方は 2 通りで、両方とも合格が必要:
  (a) 作るときと同じ（p95 から −10 dB）で、測った値が 160〜600 ms の帯の中。
  (b) 雑音の床基準（末尾の静かなフレームが床から +6 dB 以内）で測った値の帯。
  600 ms 超の件数は別に出す。割り当てと測った値の一致も出す。
参考（毎回出す。判定には使わない）:
- 非線形（勾配ブースティング）の値。特徴は 5 つ、と、無音区間の音量・末尾 20〜50 ms の音量を足した 7 つ。
- 話題×判定の V（PLAN §5-4 の項目ではない。参考）。
使い方: python check_cv.py manifest.jsonl --audio-root . --out report.json
"""
import argparse, json, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import check_points as c
import lib_points_audio as lp
from sklearn.ensemble import HistGradientBoostingClassifier

SR = lp.SR


def ext_features(wav):
    """PLAN の 5 特徴に、無音区間の音量と、末尾 20〜50 ms の音量を足す（参考）。"""
    base = c.features(wav)
    tail = lp.trailing_silence_ms(wav)
    e = max(1, len(wav) - int(SR * tail / 1000))
    sil = wav[e:]
    sil_db = 20 * np.log10(np.sqrt(np.mean(sil.astype(np.float64) ** 2)) + 1e-9) if len(sil) else -120.0
    s20, s50 = max(0, e - int(SR * 0.050)), max(0, e - int(SR * 0.020))
    seg = wav[s20:s50] if s50 > s20 else wav[max(0, e - 1):e]
    end_db = 20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9)
    return base + [sil_db, end_db]


def cv_eval(X, y, groups, make, folds, rng):
    spk = np.unique(groups)
    rng.shuffle(spk)
    fold_of = {s: i % folds for i, s in enumerate(spk)}
    f = np.array([fold_of[g] for g in groups])
    aucs = []
    for k in range(folds):
        tr, te = f != k, f == k
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        p = make(X[tr], y[tr], X[te])
        aucs.append(c.auc(p, y[te]))
    return float(np.mean(aucs)) if aucs else float("nan")


def linear(Xtr, ytr, Xte):
    return c.logreg_fit(Xtr, ytr)(Xte)


def gbdt(Xtr, ytr, Xte):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=1)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def disc(v):
    return float(max(v, 1 - v))


def check_pair(rows, a, root, bset, repeats=10, perms=50, seed=1):
    sel = [r for r in rows if (c.cls(r) == a or c.cls(r) in bset) and r.get("wav")]
    W = [lp.read_wav_16k(root / r["wav"]) for r in sel]
    X5 = np.array([c.features(w) for w in W], float)
    XE = np.array([ext_features(w) for w in W], float)
    y = np.array([1 if c.cls(r) == a else 0 for r in sel])
    g = np.array([r["user_speaker"] for r in sel])
    ev = np.array([r["split"] == "eval" for r in sel])
    rng = np.random.default_rng(seed)
    lin = [cv_eval(X5, y, g, linear, 5, rng) for _ in range(repeats)]
    null = []
    for _ in range(perms):
        yp = y.copy()
        for s in np.unique(g):
            idx = np.where(g == s)[0]
            yp[idx] = rng.permutation(yp[idx])
        null.append(cv_eval(X5, yp, g, linear, 5, rng))
    m = float(np.mean(lin))
    gb5 = cv_eval(X5, y, g, gbdt, 5, rng)
    gbE = cv_eval(XE, y, g, gbdt, 5, rng)
    ev_only = c.auc(linear(X5[~ev], y[~ev], X5[ev]), y[ev]) if ev.sum() > 10 and (~ev).sum() > 10 else float("nan")
    return dict(n=int(len(y)), n_eval=int(ev.sum()),
                official_linear_disc=round(disc(m), 3), official_sd=round(float(np.std(lin)), 3),
                official_null_p95=round(float(np.percentile(null, 95)), 3),
                status="PASS" if disc(m) <= 0.55 else "FAIL",
                ref_gbdt_5features_disc=round(disc(gb5), 3), ref_gbdt_7features_disc=round(disc(gbE), 3),
                ref_eval_only_linear_disc=round(disc(float(ev_only)), 3) if ev_only == ev_only else None)


def tail_floor_ms(wav, frame_ms=10.0):
    """雑音の床基準の末尾無音（参考ではなく検査 3(b)）: 末尾から、床の +6 dB 以内のフレームを数える。床は最も静かな 10% の平均。"""
    hop = int(SR * frame_ms / 1000)
    n = len(wav) // hop
    if n < 5:
        return 0.0
    fr = np.sqrt(np.mean(wav[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)) + 1e-9
    k = max(1, n // 10)
    floor = float(np.sort(fr)[:k].mean())
    cnt = 0
    for v in fr[::-1]:
        if v <= floor * 10 ** (6 / 20):
            cnt += 1
        else:
            break
    return cnt * frame_ms


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--audio-root", required=True); ap.add_argument("--out", default="cv.json")
    a = ap.parse_args()
    root = pathlib.Path(a.audio_root)
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    out = {}
    out["検査2 SPEAK vs 間"] = check_pair(rows, "SPEAK", root, {"LISTEN_gap"})
    out["検査2 YIELD vs 再生中 LISTEN（相槌と曖昧な頭）"] = check_pair(rows, "YIELD", root, {"LISTEN_play", "LISTEN_head"})
    # 検査 3
    sp = [r for r in rows if c.cls(r) == "SPEAK" and r.get("wav")]
    gp = [r for r in rows if c.cls(r) == "LISTEN_gap" and r.get("wav")]
    def meas(rs, fn):
        return np.array([fn(lp.read_wav_16k(root / r["wav"])) for r in rs], float)
    ms, mg = meas(sp, lp.trailing_silence_ms), meas(gp, lp.trailing_silence_ms)
    fs, fg = meas(sp, tail_floor_ms), meas(gp, tail_floor_ms)
    asg_s = np.array([r.get("pause_ms") or 0 for r in sp], float)
    asg_g = np.array([r.get("pause_ms") or 0 for r in gp], float)
    def ks_band(x, y_):
        xs, ys = x[(x >= 160) & (x <= 600)], y_[(y_ >= 160) & (y_ <= 600)]
        if len(xs) > 10 and len(ys) > 10:
            d, p = c.ks_2samp(xs, ys)
        else:
            d, p = float("nan"), float("nan")
        return dict(D=round(float(d), 3), p=round(float(p), 3), n_speak=int(len(xs)), n_gap=int(len(ys)),
                    status="PASS" if p >= 0.05 else "FAIL")
    out["検査3(a) 無音 KS（作るときと同じ測り方、160〜600 ms）"] = ks_band(ms, mg)
    out["検査3(b) 無音 KS（雑音の床基準、160〜600 ms）"] = ks_band(fs, fg)
    out["検査3 参考: 600 ms 超（作るときの測り方）"] = dict(speak=int((ms > 600).sum()), gap=int((mg > 600).sum()),
                                                  assigned_speak=int((asg_s > 600).sum()), assigned_gap=int((asg_g > 600).sum()))
    out["検査3 参考: 割り当てと測った値の一致"] = dict(
        speak_corr=round(float(np.corrcoef(ms, asg_s)[0, 1]), 3), gap_corr=round(float(np.corrcoef(mg, asg_g)[0, 1]), 3),
        gap_abs_diff_p90=float(np.percentile(np.abs(mg - asg_g), 90)))
    # 判定ごとの不足（枠の数との比較）は quota_fill_report.json で見る
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
