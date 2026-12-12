"""検査 4 の話者×判定 V を、合成だけ / YODAS を含む の両方で出す（PLAN §5-4 の指標は変えない）。
参考として、補正付き V（Bergsma）と、ラベルを無作為に入れ替えた下限（順列 200 回）も出す。
使い方: python check_bias_strat.py manifest.jsonl --out report.json
"""
import argparse, collections, json, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import check_points as c


def table(pairs):
    xs = sorted({a for a, _ in pairs}); ys = sorted({b for _, b in pairs})
    xi = {v: i for i, v in enumerate(xs)}; yi = {v: i for i, v in enumerate(ys)}
    M = np.zeros((len(xs), len(ys)))
    for a, b in pairs:
        M[xi[a], yi[b]] += 1
    return M


def chi2(M):
    N = M.sum(); E = np.outer(M.sum(1), M.sum(0)) / N
    m = E > 0
    return float(((M - E) ** 2 / np.where(m, E, 1))[m].sum())


def cramer(M):
    N = M.sum(); r, k = M.shape
    return float(np.sqrt(chi2(M) / (N * (min(r, k) - 1))))


def bergsma(M):
    N = M.sum(); r, k = M.shape
    phi2 = chi2(M) / N
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (N - 1))
    rc = r - (r - 1) ** 2 / (N - 1); kc = k - (k - 1) ** 2 / (N - 1)
    return float(np.sqrt(phi2c / min(kc - 1, rc - 1))) if min(kc - 1, rc - 1) > 0 else float("nan")


def perm_floor(pairs, n=200, seed=1):
    rng = np.random.default_rng(seed)
    a = [p[0] for p in pairs]; b = [p[1] for p in pairs]
    vals = []
    for _ in range(n):
        rng.shuffle(b)
        vals.append(cramer(table(list(zip(a, b)))))
    return float(np.median(vals)), float(np.min(vals))


def report_for(rows):
    pairs = [(r["user_speaker"], c.cls(r)) for r in rows if r["action"] != "IDLE"]
    M = table(pairs)
    med, mn = perm_floor(pairs)
    return dict(n=len(pairs), speakers=M.shape[0], cramers_V=round(cramer(M), 4), bergsma_V=round(bergsma(M), 4),
                perm_median=round(med, 4), perm_min=round(mn, 4), status="PASS" if cramer(M) <= 0.05 else "FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--out", default="bias_strat.json")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    syn = [r for r in rows if not str(r.get("user_speaker") or "").startswith("yodas:")]
    out = {"synthetic_only": report_for(syn), "with_yodas": report_for(rows)}
    per = collections.Counter(r["user_speaker"] for r in syn if r["action"] != "IDLE")
    out["synthetic_speaker_count"] = len(per)
    out["synthetic_per_speaker_min_max"] = [min(per.values()), max(per.values())]
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
