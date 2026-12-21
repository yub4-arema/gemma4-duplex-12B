"""Deterministic unit tests for v091 measurement infrastructure (eval_metrics & audit_splits)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_splits as aud
import eval_metrics as em


def test_bootstrap_proportion_deterministic_and_bounds():
    hits = [True] * 25 + [False] * 3
    a = em.bootstrap_proportion(hits, n_boot=1000, seed=42)
    b = em.bootstrap_proportion(hits, n_boot=1000, seed=42)
    assert a == b
    assert a.n == 28
    assert pytest.approx(a.value, abs=1e-9) == 25 / 28
    assert 0.0 <= a.ci_low < a.value < a.ci_high <= 1.0
    # n=28 at 25/28 has wide uncertainty (~20pt width), proving 1-clip diff is noise
    assert (a.ci_high - a.ci_low) > 0.15


def test_bootstrap_cluster_wider_than_iid_when_correlated():
    # 10 speakers, 8 speakers all-1, 2 speakers all-0 (10 clips each)
    vals = [1.0] * 80 + [0.0] * 20
    spks = [f"s{i // 10}" for i in range(100)]
    ci_iid = em.bootstrap_stat(vals, "mean", n_boot=2000, seed=7)
    ci_cl = em.bootstrap_stat(vals, "mean", clusters=spks, n_boot=2000, seed=7)
    assert ci_cl.n_clusters == 10
    assert (ci_cl.ci_high - ci_cl.ci_low) > (ci_iid.ci_high - ci_iid.ci_low)


def test_paired_bootstrap_delta_verdicts():
    champ = [0.0] * 30 + [1.0] * 20
    better = [0.0] * 10 + [1.0] * 40
    res_up = em.paired_bootstrap_delta(better, champ, higher_is_better=True, n_boot=1000, seed=1)
    assert res_up["verdict"] == "improved"
    assert res_up["delta"] == pytest.approx(0.4, abs=1e-6)

    res_dn = em.paired_bootstrap_delta(champ, better, higher_is_better=True, n_boot=1000, seed=1)
    assert res_dn["verdict"] == "regressed"

    # For latency (lower is better), smaller values are "improved"
    lat_champ = [600.0 + i for i in range(40)]
    lat_fast = [450.0 + i for i in range(40)]
    res_lat = em.paired_bootstrap_delta(lat_fast, lat_champ, stat="median", higher_is_better=False, n_boot=1000, seed=1)
    assert res_lat["verdict"] == "improved"
    assert res_lat["delta"] < 0.0

    # 1-clip difference on n=28 must be inconclusive
    c28 = [1.0] * 25 + [0.0] * 3
    p28 = [1.0] * 26 + [0.0] * 2
    res_noise = em.paired_bootstrap_delta(p28, c28, higher_is_better=True, n_boot=1000, seed=1)
    assert res_noise["verdict"] == "inconclusive"


def test_format_rail_output():
    txt = em.format_rail_output(0.91234, {"yield_ms": 540.12345, "mid_err": 0.074})
    lines = txt.splitlines()
    assert lines[0] == "score=0.9123"
    assert "metric.mid_err=0.0740" in lines
    assert "metric.yield_ms=540.1235" in lines


def test_audit_splits_clean_passes():
    def mk(prefix, spks, noun):
        rows = []
        for i in range(40):
            cls = "speak" if i % 2 == 0 else "listen"
            pair = i // 2
            rows.append({
                "id": f"{prefix}_{i}",
                "speaker": spks[i % len(spks)],
                "domain": f"{prefix}_dom_{i}",
                "category": cls,
                "full_text": f"{prefix}_{noun}_{i:04d}_" + ("あいうえおかきく" if prefix == "tr" else "さしすせそたちつ"),
                "audio_path": f"{prefix}_{i}.wav",
                "meta": {"duration_ms": 1500.0 + pair * 100.0, "lead_in_ms": 200.0 + (pair % 5) * 80.0},
            })
        return rows

    rep = aud.audit_splits({"train": mk("tr", ["s1", "s2"], "林檎"), "val": mk("va", ["s3", "s4"], "葡萄")})
    assert rep["all_pass"], rep["blockers"]


def test_audit_splits_catches_speaker_ngram_and_length_leaks():
    tr = [
        {"id": "t1", "speaker": "spk_shared", "category": "speak", "full_text": "これは全く同じ共通の文章です", "audio_path": "a.wav", "meta": {"duration_ms": 1000.0, "lead_in_ms": 200.0}},
        {"id": "t2", "speaker": "spk_tr", "category": "listen", "full_text": "別の学習データ発話サンプル", "audio_path": "b.wav", "meta": {"duration_ms": 5000.0, "lead_in_ms": 600.0}},
    ]
    va = [
        {"id": "v1", "speaker": "spk_shared", "category": "speak", "full_text": "これは全く同じ共通の文章です", "audio_path": "a.wav", "meta": {"duration_ms": 1200.0, "lead_in_ms": 210.0}},
        {"id": "v2", "speaker": "spk_va", "category": "listen", "full_text": "検証用の完全独立な短い文", "audio_path": "d.wav", "meta": {"duration_ms": 4800.0, "lead_in_ms": 590.0}},
    ]
    rep = aud.audit_splits({"train": tr, "val": va})
    assert not rep["all_pass"]
    joined = "\n".join(rep["blockers"])
    assert "speaker_overlap=1" in joined
    assert "audio_overlap=1" in joined
    assert "ngram_8_overlap=" in joined
    assert "duration_auc=1.0000" in joined
    assert "lead_in_auc=1.0000" in joined
