"""Unit tests for pure-NumPy statistical audit metrics (KS, grouped CV AUC, Cramér's V, 8-gram)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

V09_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(V09_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(V09_SCRIPTS))

from audit_dataset import (  # noqa: E402
    cramers_v,
    extract_char_ngrams,
    grouped_cv_auc,
    ks_2samp_pvalue,
)


def test_ks_2samp_identical_vs_shifted_distributions() -> None:
    rng = np.random.default_rng(123)
    same_a = rng.uniform(160.0, 600.0, size=180)
    same_b = rng.uniform(160.0, 600.0, size=180)
    _, p_same = ks_2samp_pvalue(same_a, same_b)
    assert p_same > 0.20

    shifted_a = rng.uniform(160.0, 320.0, size=150)
    shifted_b = rng.uniform(360.0, 600.0, size=150)
    d_shift, p_shift = ks_2samp_pvalue(shifted_a, shifted_b)
    assert d_shift > 0.90
    assert p_shift < 0.01


def test_grouped_cv_auc_distinguishes_noise_from_shortcut() -> None:
    rng = np.random.default_rng(456)
    n = 300
    groups = [f"spk_{i % 15}" for i in range(n)]
    y = np.asarray([i % 2 for i in range(n)], dtype=np.int64)

    X_clean = rng.normal(size=(n, 3))
    auc_clean = grouped_cv_auc(X_clean, y, groups, n_splits=5)
    assert 0.45 <= auc_clean <= 0.58

    X_leaky = X_clean.copy()
    X_leaky[:, 0] += y * 2.5
    auc_leaky = grouped_cv_auc(X_leaky, y, groups, n_splits=5)
    assert auc_leaky > 0.85


def test_cramers_v_detects_speaker_bias_and_accepts_balanced_splits() -> None:
    speakers = [f"spk_{i % 10}" for i in range(200)]
    balanced = [(i + (i // 10)) % 4 for i in range(200)]
    assert cramers_v(speakers, balanced) <= 0.05

    skewed = [0 if (i % 10) < 5 else 1 for i in range(200)]
    assert cramers_v(speakers, skewed) > 0.80


def test_extract_char_ngrams_strips_tags_and_ignores_short_backchannels() -> None:
    assert extract_char_ngrams("なるほどなるほど", n=8) == set()
    g1 = extract_char_ngrams("[calm, dry]昨日の夜、[pause]駅前のカフェに行ったんだよ", n=8)
    g2 = extract_char_ngrams("<slow>昨日の夜、駅前のカフェに行ったんだよ</slow>", n=8)
    assert len(g1 & g2) > 5
