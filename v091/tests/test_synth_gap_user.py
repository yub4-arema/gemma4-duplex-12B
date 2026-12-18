"""ACT_USER の正例を作る道具 train/head/synth_gap_user.py の仕様。実装より先のテスト（PLAN「USER 正例の作り直し」＋沈黙は 240〜10000 ms、メインの決定）。
TTS・torch・音声ファイルなしで回る（計画と波形の組み立ては numpy だけの関数にして、TTS 呼び出しは main に閉じる）。

決めた名前（変えるなら先に test に連絡）:
  MIN_SILENCE_MS = 240.0, MAX_SILENCE_MS = 10000.0, FADE_MS = 20.0, TICK_MS = 240.0
  plan_row(script: dict, kind="voice") -> dict
      script は {"id", "ai_segments", "onset_seg", "user_text"}。戻りは {"id","cut","history_text","gap_silence_ms","user_text","seed"}。
      cut: "full" なら "".join(ai_segments)、"mid" なら "".join(ai_segments[:onset_seg + 1])。cut・gap_silence_ms・seed は script["id"] だけから決まる。
      gap_silence_ms は [240, 10000]。kind="nonvoice" の計画は user_text が None（声のない負例）。
  splice_with_noise(silence_ms, voice, noise, sr, fade_ms=FADE_MS) -> float32 配列
      長さ = round(sr * silence_ms / 1000) + len(voice)。声は沈黙の終わりから fade_ms の線形フェードインで入る。
      背景ノイズ noise は、継ぎ目の後でなく「クリップ全体」に 1 回だけ足す（noise が短ければ ValueError）。
  build_row(plan, n_samples, sr) -> dict   学習の表の行（head="gap"）。user_onset_ms = 声のある計画なら gap_silence_ms、声のない計画なら None。
      expect="stay"、gap_kind="initiative"、silence_from_ms=0.0、n_ticks = ceil(長さ / 240)、cut・gap_silence_ms・seed も持つ。
  eligible_scripts(scripts, eval_ids=()) -> list   synth_all._val(id) が真の台本と eval_ids の id を外す。
"""
from __future__ import annotations

import ast
import importlib
import inspect
import math

import numpy as np
import pytest

from test_head_all import HEAD, mod

SR = 16000


def S():
    return mod("synth_gap_user")


def script(i, n_seg=4, onset_seg=2):
    segs = [f"区切り{i}の{k}番目の文、" for k in range(n_seg)]
    segs[-1] = segs[-1][:-1] + "。"
    return {"id": f"g7_barge_{i:04d}", "ai_segments": segs, "onset_seg": onset_seg, "user_text": f"待って、{i}の話は違うよ"}


# ---------------------------------------------------------------- 計画（台本の id だけから決まる）
def test_plan_is_reproducible_and_depends_on_the_script_id_only():
    s = S()
    a = s.plan_row(script(1))
    assert a == s.plan_row(script(1)) and a["id"] == script(1)["id"]
    other = {**script(1), "user_text": "別の文", "ai_segments": script(1)["ai_segments"][:]}
    assert {k: a[k] for k in ("cut", "gap_silence_ms", "seed")} == {k: s.plan_row(other)[k] for k in ("cut", "gap_silence_ms", "seed")}
    assert s.plan_row(script(2))["seed"] != a["seed"]


def test_cut_decides_how_much_of_the_reply_is_in_the_history():
    s = S()
    seen = set()
    for i in range(60):
        sc = script(i, n_seg=5, onset_seg=2)
        p = s.plan_row(sc)
        seen.add(p["cut"])
        want = "".join(sc["ai_segments"]) if p["cut"] == "full" else "".join(sc["ai_segments"][:3])
        assert p["history_text"] == want
    assert seen == {"full", "mid"}


def test_cut_is_about_half_and_half_over_many_scripts():
    s = S()
    mid = sum(s.plan_row(script(i))["cut"] == "mid" for i in range(600))
    assert 0.4 <= mid / 600 <= 0.6


def test_silence_covers_one_tick_to_ten_seconds_and_is_spread_out():
    s = S()
    assert (s.MIN_SILENCE_MS, s.MAX_SILENCE_MS, s.TICK_MS) == (240.0, 10000.0, 240.0)
    v = np.array([s.plan_row(script(i))["gap_silence_ms"] for i in range(600)])
    assert v.min() >= 240.0 and v.max() <= 10000.0
    assert (v <= 720.0).mean() >= 0.01 and (v >= 9000.0).mean() >= 0.03   # 両端が空かない（短い沈黙も 10 秒もある）
    assert 3000.0 <= np.median(v) <= 7000.0
    assert v.std() > 2000.0 and len(np.unique(v)) > 300


def test_nonvoice_plan_has_no_user_voice_and_a_voice_plan_has_one():
    s = S()
    assert s.plan_row(script(3), kind="nonvoice")["user_text"] is None
    assert s.plan_row(script(3))["user_text"] == script(3)["user_text"]
    with pytest.raises(ValueError):
        s.plan_row({**script(3), "onset_seg": 0})   # 先頭の区切りは選べない
    with pytest.raises(ValueError):
        s.plan_row(script(3), kind="other")


# ---------------------------------------------------------------- 波形: 継ぎ目の段差とノイズ
def test_splice_length_and_voice_enters_at_the_end_of_the_silence_with_a_crossfade():
    s = S()
    voice = np.ones(SR // 2, np.float32)
    noise = np.zeros(SR * 12, np.float32)
    out = s.splice_with_noise(1000.0, voice, noise, SR)
    onset, fade = SR, int(round(SR * s.FADE_MS / 1000.0))
    assert out.dtype == np.float32 and len(out) == onset + len(voice)
    assert (out[:onset] == 0).all()                                  # 沈黙（ノイズなし）は 0
    assert (out[onset + fade :] == 1.0).all()                        # フェードの後は声そのもの
    ramp = out[onset - 1 : onset + fade + 1]
    assert (np.diff(ramp) >= 0).all() and np.abs(np.diff(ramp)).max() <= 2.0 / fade  # 段差なし（20 ms の線形フェード）


def test_background_noise_is_added_once_over_the_whole_clip_without_a_seam():
    s = S()
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(SR * 12) * 0.05).astype(np.float32)
    voice = np.zeros(SR, np.float32)                                  # 声が無音なら、出力はノイズそのもの（継ぎ目で何も変わらない）
    out = s.splice_with_noise(2000.0, voice, noise, SR)
    assert np.allclose(out, noise[: len(out)], atol=1e-7)
    again = s.splice_with_noise(2000.0, voice, noise, SR)
    assert np.array_equal(out, again)                                 # 同じ入力ならバイト単位で同じ
    loud = (rng.standard_normal(SR) * 0.3).astype(np.float32)
    mixed = s.splice_with_noise(2000.0, loud, noise, SR)
    onset = 2 * SR
    assert np.allclose(mixed[:onset], noise[:onset], atol=1e-7)       # 沈黙の側にノイズが続いている
    assert np.allclose(mixed[onset + SR // 10 :], loud[SR // 10 :] + noise[onset + SR // 10 : len(mixed)], atol=1e-6)  # 声の側も同じ列


def test_noise_shorter_than_the_clip_is_refused():
    s = S()
    with pytest.raises(ValueError):
        s.splice_with_noise(5000.0, np.zeros(SR, np.float32), np.zeros(SR * 3, np.float32), SR)


# ---------------------------------------------------------------- 行: user_onset_ms は合成の時の値
@pytest.mark.parametrize("silence_ms", [240.0, 1000.0, 5555.0, 10000.0])
def test_row_onset_is_the_silence_length_and_passes_the_gap_labels(silence_ms):
    s = S()
    ma = mod("manifest_all")
    plan = {**s.plan_row(script(4)), "gap_silence_ms": silence_ms}
    voice_n = SR * 2
    n = int(round(SR * silence_ms / 1000.0)) + voice_n
    row = s.build_row(plan, n, SR)
    assert row["head"] == "gap" and row["expect"] == "stay" and row["silence_from_ms"] == 0.0 and row["user_onset_ms"] == silence_ms
    assert row["n_ticks"] == math.ceil(n / SR * 1000.0 / 240.0)
    assert (row["cut"], row["gap_silence_ms"], row["seed"]) == (plan["cut"], silence_ms, plan["seed"])
    y = ma.row_labels(row)                                            # gap_labels の検査（onset が行の範囲内）を通る
    first = y.index(ma.USER)
    assert y[:first] == [0] * first and y.count(ma.USER) == min(ma.USER_LABEL_TICKS, row["n_ticks"] - first)


def test_a_row_with_a_voice_has_an_onset_and_a_nonvoice_row_has_none():
    s = S()
    ma = mod("manifest_all")
    voice = s.build_row(s.plan_row(script(5)), SR * 8, SR)
    non = s.build_row(s.plan_row(script(5), kind="nonvoice"), SR * 8, SR)
    assert voice["user_onset_ms"] is not None and non["user_onset_ms"] is None
    assert ma.row_labels(non) == [0] * non["n_ticks"]                 # 声のない行は全部 WAIT（声を持つ負例は作らない）
    for kind in ("voice", "nonvoice"):
        p = s.plan_row(script(6), kind=kind)
        r = s.build_row(p, SR * 8, SR)
        assert (p["user_text"] is None) == (r["user_onset_ms"] is None)


# ---------------------------------------------------------------- val・評価を使わない（G3 と評価の分離）
def test_eligible_scripts_drop_val_and_eval_ids():
    s = S()
    sa = mod("synth_all")
    pool = [script(i) for i in range(300)]
    got = s.eligible_scripts(pool, eval_ids={pool[0]["id"], pool[1]["id"]})
    ids = {x["id"] for x in got}
    assert pool[0]["id"] not in ids and pool[1]["id"] not in ids
    assert not any(sa._val(x["id"]) for x in got) and any(sa._val(x["id"]) for x in pool)
    assert len(got) > 200


def test_module_uses_excluded_speakers_and_no_clock_or_volume_decisions():
    src = (HEAD / "synth_gap_user.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "excluded" in names, "rail/data の話者・文・音を外す M.excluded を使っていない"
    assert not [x for x in names if any(c in x.lower() for c in ("rms", "vad", "energy", "amplitude", "elapsed"))]
    fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"plan_row", "splice_with_noise", "build_row", "eligible_scripts", "main"} <= fns
    assert not any(isinstance(n, ast.Import) and any(a.name in ("torch", "httpx") for a in n.names) for n in tree.body), "トップレベルで torch・httpx を読まない（TTS は main の中）"
