"""判定点の検査 1〜4（PLAN §5）。学習の前に全部通す。検査 5（意味）は人が読む（meaning_check.md）。

入力: manifest.jsonl（1 行 = 1 判定点の音。キー: pid, split, action(SPEAK/LISTEN/YIELD/IDLE),
      kind(gap/mid/speak/barge/backchannel/idle), wav（相対パス）, pause_ms, user_speaker, domain）
使い方: python check_points.py manifest.jsonl --audio-root <dir> [--out report.json]

1 強制アラインメント: pyopenjtalk と pydomino が要る。未導入なら「未実行」と出す（実行はしない）。
2 近道の検査: 音響と時間だけで SPEAK と LISTEN（間）を当てる分類器の AUC ≤ 0.55（YIELD と再生中の LISTEN も同じ）。
3 無音の分布: 160〜600 ms の帯で SPEAK と LISTEN（間）の末尾無音が同じ分布（KS 検定、p ≥ 0.05）。
4 偏り: 話者と判定の Cramér's V ≤ 0.05、デジタルゼロ ≤ 0.1%、欠けた WAV 0、学習と評価の話者・話題の重なり 0。
"""
import argparse, json, pathlib, sys, collections
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import lib_points_audio as lp


def cls(r):
    """判定の種類。LISTEN は間（gap）と再生中（backchannel）と最中（mid）に分ける。"""
    if r["action"] == "LISTEN":
        return {"gap": "LISTEN_gap", "gap_real": "LISTEN_gap", "mid": "LISTEN_mid", "backchannel": "LISTEN_play", "head": "LISTEN_head"}.get(r.get("kind"), "LISTEN_other")
    return r["action"]


def ks_2samp(a, b):
    """二標本 KS 検定（numpy だけ）。D と漸近 p 値（Kolmogorov 分布）。"""
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / len(a)
    cdf_b = np.searchsorted(b, allv, side="right") / len(b)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    n = len(a) * len(b) / (len(a) + len(b))
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * d
    p = 2 * sum((-1) ** (k - 1) * np.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def auc(scores, labels):
    """ROC の AUC（順位和）。labels は 0/1。"""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    order = scores.argsort()
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = labels.sum(), (1 - labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logreg_fit(X, y, iters=800, lr=0.1, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return lambda Q: ((Q - mu) / sd) @ w + b


def f0_slope(wav, sr=lp.SR, tail_ms=100):
    """末尾 100 ms の F0 の傾き（Hz/フレーム）。自己相関で 70〜400 Hz を探す。"""
    hop, win = int(sr * 0.01), int(sr * 0.04)
    seg = wav[-int(sr * tail_ms / 1000) - win:]
    f0s = []
    for s in range(0, max(1, len(seg) - win - hop), hop):
        fr = seg[s: s + win].astype(np.float64)
        if np.sqrt(np.mean(fr ** 2)) < 1e-4:
            continue
        ac = np.correlate(fr, fr, "full")[win - 1:]
        lo, hi = int(sr / 400), min(int(sr / 70), len(ac) - 1)
        if hi <= lo:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.3 * ac[0]:
            f0s.append(sr / lag)
    if len(f0s) < 3:
        return 0.0
    return float(np.polyfit(np.arange(len(f0s)), f0s, 1)[0])


def features(wav):
    """近道の特徴量。末尾の無音を除いた発話の末尾（2026-12-12 夜（3）: 設計レビュー 5-1 に従い、部屋の音ではなく発話の末尾で測る）。"""
    sec = len(wav) / lp.SR
    tail = lp.trailing_silence_ms(wav)
    e = max(1, len(wav) - int(lp.SR * tail / 1000))
    sp = wav[:e]  # 発話の本体（末尾の無音の手前まで）
    last = sp[-int(lp.SR * 0.1):] if len(sp) >= lp.SR // 10 else sp
    rms_db = 20 * np.log10(np.sqrt(np.mean(last.astype(np.float64) ** 2)) + 1e-9)
    env = np.abs(sp).reshape(-1)[: len(sp) // 160 * 160].reshape(-1, 160).mean(1)
    env_slope = float(np.polyfit(np.arange(len(env[-10:])), env[-10:], 1)[0]) if len(env) >= 10 else 0.0
    return [sec, tail, rms_db, f0_slope(sp), env_slope]


def edit_distance(a, b):
    """二つの列の編集距離（挿入・削除・置換が 1）。"""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


TAIL_PHONES = 10  # 末尾 4〜6 モーラ ≒ 音素 10 個（母音と子音の並び）


def check_align(rows, audio_root, user_root=None):
    """検査 1: 切った音を、台本の文で強制アラインメントし直して末尾を照合する。
    - 音素: 末尾 10 音素の編集距離（台本の音素列 vs 整列の音素列）
    - 時刻: 整列の最後の音素の終わり と 測った末尾無音の始まり のずれ（ms）
    AI の再生音を重ねた点は、重ねる前のユーザーの音（wav_user_only）で照合する。
    判定の閾値（私の決め。PLAN は数を書いていない）: 編集距離 ≤ 1 が 95% 以上、時刻ずれの中央値 ≤ 30 ms。"""
    try:
        import align_lib as al
    except Exception as e:  # pyopenjtalk / pydomino が無いとき
        return dict(status="未実行", reason=f"import 失敗: {e}")
    eds, errs, fails, per_kind = [], [], 0, collections.Counter()
    for r in rows:
        if r["action"] == "IDLE" or not r.get("heard"):
            continue
        path = None
        if r.get("wav_user_only"):
            path = audio_root / r["wav_user_only"]
        elif r.get("wav"):
            path = audio_root / r["wav"]
        if path is None or not path.exists():
            fails += 1; continue
        try:
            y = lp.read_wav_16k(path)
            segs, ph = al.align(y, r["heard"])
        except Exception:
            fails += 1; continue
        real = [(s_, e_, p_) for s_, e_, p_ in segs if p_ != "pau"]
        if not real:
            fails += 1; continue
        ref = [p_ for p_ in ph if p_ != "pau"][-TAIL_PHONES:]
        hyp = [p_ for _, _, p_ in real][-TAIL_PHONES:]
        ed = edit_distance(ref, hyp)
        tail = lp.trailing_silence_ms(y)
        err_ms = (real[-1][1] - (len(y) / lp.SR - tail / 1000.0)) * 1000.0
        eds.append(ed); errs.append(err_ms); per_kind[cls(r)] += 1
    if not eds:
        return dict(status="データ不足", n=0, failed=fails)
    eds, errs = np.array(eds), np.array(errs)
    rate = float(np.mean(eds <= 1))
    med_abs = float(np.median(np.abs(errs)))
    ok = rate >= 0.95 and med_abs <= 30.0
    return dict(status="PASS" if ok else "FAIL", n=int(len(eds)), failed=fails,
                edit_le1_rate=round(rate, 4), edit_median=float(np.median(eds)), edit_max=int(eds.max()),
                timing_median_abs_ms=round(med_abs, 1), timing_p95_abs_ms=round(float(np.percentile(np.abs(errs), 95)), 1),
                n_by_kind=dict(per_kind))


def check_shortcut(rows, pairs, audio_root):
    out = {}
    for a, b in pairs:
        X, y, s = [], [], []
        for r in rows:
            if cls(r) not in (a, b) or not r.get("wav"):
                continue
            wav = lp.read_wav_16k(audio_root / r["wav"])
            X.append(features(wav)); y.append(1 if cls(r) == a else 0); s.append(r["split"])
        X, y, s = np.array(X), np.array(y), np.array(s)
        tr, ev = s == "train", s == "eval"
        if tr.sum() < 10 or ev.sum() < 10 or len(set(y[tr])) < 2 or len(set(y[ev])) < 2:
            out[f"{a}_vs_{b}"] = dict(status="データ不足", n=int(len(y)))
            continue
        f = logreg_fit(X[tr], y[tr])
        a_ev = auc(f(X[ev]), y[ev])
        # 両側で見る: AUC が 0.45 を下回る（符号が逆の近道）も近道。max(AUC, 1-AUC) ≤ 0.55
        strength = max(a_ev, 1 - a_ev)
        out[f"{a}_vs_{b}"] = dict(status="PASS" if strength <= 0.55 else "FAIL", auc_eval=round(a_ev, 3),
                                  discriminability=round(strength, 3), n_eval=int(ev.sum()))
    return out


def check_silence_ks(rows, audio_root):
    sp, gap = [], []
    for r in rows:
        if not r.get("wav"):
            continue
        if cls(r) in ("SPEAK", "LISTEN_gap"):
            t = lp.trailing_silence_ms(lp.read_wav_16k(audio_root / r["wav"]))
            if 160 <= t <= 600:
                (sp if cls(r) == "SPEAK" else gap).append(t)
    if len(sp) < 10 or len(gap) < 10:
        return dict(status="データ不足", n_speak=len(sp), n_gap=len(gap))
    d, p = ks_2samp(np.array(sp), np.array(gap))
    return dict(status="PASS" if p >= 0.05 else "FAIL", D=round(d, 3), p=round(p, 3), n_speak=len(sp), n_gap=len(gap))


def cramers_v(pairs):
    cats_r = sorted({a for a, _ in pairs}); cats_c = sorted({b for _, b in pairs})
    M = np.zeros((len(cats_r), len(cats_c)))
    ri = {k: i for i, k in enumerate(cats_r)}; ci = {k: i for i, k in enumerate(cats_c)}
    for a, b in pairs:
        M[ri[a], ci[b]] += 1
    n = M.sum()
    E = np.outer(M.sum(1), M.sum(0)) / n
    chi2 = float(((M - E) ** 2 / np.where(E == 0, 1, E)).sum())
    k = min(M.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 and n > 0 else 0.0


def check_bias(rows, audio_root):
    res = {}
    talk = [r for r in rows if r["action"] != "IDLE"]  # IDLE は話者がないので V の対象外
    res["cramers_V_speaker_x_action"] = dict(value=round(cramers_v([(r["user_speaker"], r["action"]) for r in talk]), 4),
                                            status="PASS" if cramers_v([(r["user_speaker"], r["action"]) for r in talk]) <= 0.05 else "FAIL")
    res["cramers_V_domain_x_action"] = dict(value=round(cramers_v([(r["domain"], r["action"]) for r in talk]), 4),
                                           status="PASS" if cramers_v([(r["domain"], r["action"]) for r in talk]) <= 0.05 else "FAIL")
    missing, zeros, worst = 0, 0, 0.0
    for r in rows:
        if not r.get("wav"):
            continue
        p = audio_root / r["wav"]
        if not p.exists():
            missing += 1; continue
        z = lp.digital_zero_ratio(lp.read_wav_16k(p)); worst = max(worst, z)
        zeros += int(z > 0.001)
    res["欠けた WAV"] = dict(value=missing, status="PASS" if missing == 0 else "FAIL")
    res["デジタルゼロ ≤0.1% の WAV の外れ"] = dict(value=zeros, worst=round(worst, 5), status="PASS" if zeros == 0 else "FAIL")
    # IDLE は話者も話題もないので、重なりの確認から外す（None が重なると誤って FAIL になる）
    talk_rows = [r for r in rows if r["action"] != "IDLE"]
    tr_spk = {r["user_speaker"] for r in talk_rows if r["split"] == "train"}
    ev_spk = {r["user_speaker"] for r in talk_rows if r["split"] == "eval"}
    tr_dom = {r["domain"] for r in talk_rows if r["split"] == "train"}
    ev_dom = {r["domain"] for r in talk_rows if r["split"] == "eval"}
    res["学習と評価の話者の重なり"] = dict(value=len(tr_spk & ev_spk), status="PASS" if not (tr_spk & ev_spk) else "FAIL")
    res["学習と評価の話題の重なり"] = dict(value=len(tr_dom & ev_dom), status="PASS" if not (tr_dom & ev_dom) else "FAIL")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out", default="check_points_report.json")
    a = ap.parse_args()
    root = pathlib.Path(a.audio_root)
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    report = dict(n=len(rows), counts=dict(collections.Counter(cls(r) for r in rows)))
    report["検査1 アラインメント"] = check_align(rows, root)
    report["検査2 近道（AUC ≤ 0.55）"] = check_shortcut(rows, [("SPEAK", "LISTEN_gap"), ("YIELD", "LISTEN_play")], root)
    report["検査3 無音 KS（SPEAK vs LISTEN 間）"] = check_silence_ks(rows, root)
    report["検査4 偏り"] = check_bias(rows, root)
    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
