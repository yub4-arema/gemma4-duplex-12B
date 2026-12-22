"""Statistical evaluation helpers for v0.9.1: Bootstrap 95% CIs, paired deltas, and railsearch formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class StatCI:
    value: float
    ci_low: float
    ci_high: float
    n: int
    n_clusters: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "value": round(self.value, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "n": self.n,
        }
        if self.n_clusters is not None:
            out["n_clusters"] = self.n_clusters
        return out


def _group_indices(clusters: Sequence[str]) -> list[np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(str(c), []).append(i)
    return [np.asarray(idxs, dtype=np.int64) for _, idxs in sorted(groups.items())]


def bootstrap_stat(
    values: Sequence[float],
    stat: str = "mean",
    *,
    clusters: Sequence[str] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261220,
) -> StatCI:
    """Deterministic percentile Bootstrap CI (clip-level or speaker-cluster level)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return StatCI(float("nan"), float("nan"), float("nan"), 0, 0 if clusters is not None else None)
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(arr))
    if n == 1:
        return StatCI(point, point, point, 1, 1 if clusters is not None else None)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    if clusters is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        sampled = arr[idx]
        boots = sampled.mean(axis=1) if stat == "mean" else np.median(sampled, axis=1)
        n_cl = None
    else:
        if len(clusters) != n:
            raise ValueError(f"clusters length {len(clusters)} != values length {n}")
        groups = _group_indices(clusters)
        n_cl = len(groups)
        if n_cl == 1:
            return StatCI(point, point, point, n, 1)
        for b in range(n_boot):
            pick = rng.integers(0, n_cl, size=n_cl)
            sub = np.concatenate([arr[groups[g]] for g in pick])
            boots[b] = float(fn(sub))

    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return StatCI(point, lo, hi, n, n_cl)


def bootstrap_proportion(
    hits: Sequence[bool | int],
    *,
    clusters: Sequence[str] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261220,
) -> StatCI:
    return bootstrap_stat([1.0 if h else 0.0 for h in hits], "mean", clusters=clusters, n_boot=n_boot, alpha=alpha, seed=seed)


def paired_bootstrap_delta(
    challenger: Sequence[float],
    champion: Sequence[float],
    stat: str = "mean",
    *,
    higher_is_better: bool = True,
    clusters: Sequence[str] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Paired bootstrap CI for (challenger - champion). Verdict: 'improved' | 'regressed' | 'inconclusive'."""
    a = np.asarray(challenger, dtype=np.float64)
    b = np.asarray(champion, dtype=np.float64)
    if a.size != b.size:
        raise ValueError(f"Length mismatch: {a.size} vs {b.size}")
    n = int(a.size)
    if n == 0:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "verdict": "inconclusive"}

    fn = np.mean if stat == "mean" else np.median
    delta = float(fn(a) - fn(b))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    if clusters is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        sa, sb = a[idx], b[idx]
        boots = (sa.mean(axis=1) - sb.mean(axis=1)) if stat == "mean" else (np.median(sa, axis=1) - np.median(sb, axis=1))
    else:
        if len(clusters) != n:
            raise ValueError(f"clusters length {len(clusters)} != values length {n}")
        groups = _group_indices(clusters)
        n_cl = len(groups)
        for i in range(n_boot):
            pick = rng.integers(0, n_cl, size=n_cl)
            sub_a = np.concatenate([a[groups[g]] for g in pick])
            sub_b = np.concatenate([b[groups[g]] for g in pick])
            boots[i] = float(fn(sub_a) - fn(sub_b))

    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    if higher_is_better:
        verdict = "improved" if lo > 0.0 else "regressed" if hi < 0.0 else "inconclusive"
    else:
        verdict = "improved" if hi < 0.0 else "regressed" if lo > 0.0 else "inconclusive"
    return {"delta": round(delta, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6), "n": n, "verdict": verdict}


def format_rail_output(score: float | str | None, metrics: Mapping[str, float | int | str]) -> str:
    """Format stdout lines parsed by railsearch (`score=...` and `metric.<key>=<val>`)."""
    lines: list[str] = []
    if score is not None:
        lines.append(f"score={score:.4f}" if isinstance(score, float) else f"score={score}")
    for k in sorted(metrics):
        v = metrics[k]
        val = f"{v:.4f}" if isinstance(v, float) else str(v)
        lines.append(f"metric.{k}={val}")
    return "\n".join(lines)
