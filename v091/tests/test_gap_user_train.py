"""gap ヘッドの 4 出力化（ACT_USER）の学習側の仕様。実装より先のテスト（PLAN「学習側 4 出力化の形の案」）。torch なしで回る。

決めた名前（変えるなら先に test に連絡）:
  manifest_all.USER = 3
  manifest_all.gap_labels(n_ticks, silence_from_ms, expect, natural_after_s, kind, user_onset_ms=None)
      user_onset_ms を含む tick から USER_LABEL_TICKS (= 3) tick だけが USER（範囲の終わりで打ち切り）。その後ろは manifest_all.IGNORE (= -100、損失から外す)。
      それ以前は今までのラベル。tick 数は場面の値（合成の onset）から数える。時間のしきい値では決めない（G3）。
      user_onset_ms は場面の値（合成の時の話し始め）だけから来る。沈黙の長さ・音量・経過時間では決めない（G3）。
  fit_all.require_taught_outputs(state, counts) -> None   その状態の出力のどれかの正例が 0 件なら ValueError（クラス名を含める）。
  fit_all.replay_gap(...) の戻りに user_hit・user_early・user_false を足す。USER_FALSE_MAX = 0.05。
"""
from __future__ import annotations

import ast
import copy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from test_head_all import HEAD, mod
from tofu_duplex import probe as PR

ROOT = Path(__file__).resolve().parents[1]
FIT_ALL = HEAD / "fit_all.py"
TICK = 240.0


def _load_fit_all(*names):
    """fit_all.py の関数と定数だけを取り出す（torch を読まない）。"""
    tree = ast.parse(FIT_ALL.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) or (isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.Tuple)))]
    ns = {"np": np, "copy": copy}
    exec(compile(ast.Module(keep, []), "fit_all.py", "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, f"fit_all.py に {missing} がまだない"
    return types.SimpleNamespace(**{n: ns[n] for n in names})


# ---------------------------------------------------------------- ラベル
def test_user_label_index_is_the_acts_position_in_the_gap_head():
    ma = mod("manifest_all")
    assert hasattr(ma, "USER") and ma.USER == 3 and PR.HEAD_CLASSES[PR.GAP][ma.USER] == "ACT_USER"


def test_gap_labels_without_user_onset_are_unchanged():
    ma = mod("manifest_all")
    assert ma.gap_labels(30, 2400.0, "speak", 3.5, "initiative", user_onset_ms=None) == ma.gap_labels(30, 2400.0, "speak", 3.5, "initiative")
    assert ma.gap_labels(30, 2400.0, "stay", None, "continuation") == [0] * 30
    assert 3 not in ma.gap_labels(30, 2400.0, "speak", 3.5, "initiative")


@pytest.mark.parametrize("kind", ["initiative", "continuation"])
def test_user_is_three_ticks_from_the_onset_then_ignored_and_wait_before(kind):
    ma = mod("manifest_all")
    assert ma.USER_LABEL_TICKS == 3 and ma.IGNORE == -100
    y = ma.gap_labels(30, 0.0, "stay", None, kind, user_onset_ms=2000.0)
    first = next(n for n in range(30) if (n + 1) * TICK >= 2000.0)  # 他の出力と同じ「tick の終わりが時刻以降」
    assert first == 8
    assert y == [0] * first + [ma.USER] * 3 + [ma.IGNORE] * (30 - first - 3)
    assert ma.gap_labels(30, 0.0, "stay", None, kind, user_onset_ms=2000.0 + TICK)[first] == 0  # 次の tick へ動けば 1 tick 遅れる


def test_user_ticks_are_cut_at_the_end_of_the_row_and_the_count_does_not_follow_silence_length():
    ma = mod("manifest_all")
    y = ma.gap_labels(10, 0.0, "stay", None, "initiative", user_onset_ms=9 * TICK)  # onset が最後の 2 tick（8, 9）より後ろ
    assert y == [0] * 8 + [ma.USER] * 2 and ma.IGNORE not in y
    a = ma.gap_labels(40, 0.0, "stay", None, "initiative", user_onset_ms=2000.0)
    b = ma.gap_labels(40, 1000.0, "stay", None, "initiative", user_onset_ms=2000.0)  # 沈黙の長さが違っても 3 tick
    assert a.count(ma.USER) == b.count(ma.USER) == 3 and a == b


def test_user_label_follows_the_scene_value_only():
    ma = mod("manifest_all")
    a = ma.gap_labels(30, 500.0, "stay", None, "initiative", user_onset_ms=3000.0)
    b = ma.gap_labels(30, 1500.0, "stay", None, "initiative", user_onset_ms=3000.0)  # 沈黙の始まりが違っても USER の位置は同じ
    assert [n for n, v in enumerate(a) if v == 3] == [n for n, v in enumerate(b) if v == 3]
    assert len([v for v in a if v == 3]) == 3


@pytest.mark.parametrize("bad", [
    dict(expect="speak", natural_after_s=3.5, user_onset_ms=4000.0),   # 話しかけ・続きは、利用者が話し始める行にはない
    dict(expect="stay", natural_after_s=None, user_onset_ms=0.0),      # 範囲外
    dict(expect="stay", natural_after_s=None, user_onset_ms=-10.0),
    dict(expect="stay", natural_after_s=None, user_onset_ms=30 * TICK + 1.0),
    dict(expect="stay", natural_after_s=None, user_onset_ms=900.0),    # 沈黙の始まり（1000 ms）より前
])
def test_impossible_user_onset_is_refused(bad):
    ma = mod("manifest_all")
    with pytest.raises(ValueError):
        ma.gap_labels(30, 1000.0, bad["expect"], bad["natural_after_s"], "initiative", user_onset_ms=bad["user_onset_ms"])


def test_row_labels_and_gap_labels_for_row_pass_user_onset_and_listening_rows_stay_all_wait():
    ma = mod("manifest_all")
    gap = {"head": "gap", "n_ticks": 30, "silence_from_ms": 1000.0, "expect": "stay", "natural_after_s": None, "gap_kind": "continuation", "user_onset_ms": 3000.0}
    want = ma.gap_labels(30, 1000.0, "stay", None, "continuation", user_onset_ms=3000.0)
    assert ma.row_labels(gap) == want == ma.gap_labels_for_row(gap) and 3 in want
    assert ma.row_labels({**gap, "user_onset_ms": None}) == [0] * 30
    seam = {**gap, "silence_ms": 7000.0, "prev_reply_complete": False, "text": "待って"}  # 継ぎ目の情報が行にあっても、ラベルは行の onset だけで決まる
    assert ma.row_labels(seam) == want
    listening = {"head": "listening", "n_ticks": 40, "lead_ms": 240.0, "end_ms": 7500.0, "reply": True, "bc_ms": []}
    assert ma.gap_labels_for_row(listening) == [0] * 40


# ---------------------------------------------------------------- USER を教えないまま 4 出力のヘッドを書き出さない
def test_require_taught_outputs_refuses_a_head_with_an_untaught_output():
    f = _load_fit_all("require_taught_outputs")
    f.require_taught_outputs("gap", [900, 50, 40, 12])
    with pytest.raises(ValueError, match="ACT_USER"):
        f.require_taught_outputs("gap", [900, 50, 40, 0])
    with pytest.raises(ValueError):
        f.require_taught_outputs("gap", [900, 50, 40])  # 出力の数と合わない
    f.require_taught_outputs("listening", [100, 50, 30, 20])
    with pytest.raises(ValueError, match="ACT_BACKCHANNEL"):
        f.require_taught_outputs("listening", [100, 50, 30, 0])
    with pytest.raises(ValueError, match="ACT_YIELD"):
        f.require_taught_outputs("playing", [100, 50, 0])


def test_fit_all_main_checks_the_counts_before_training_and_before_writing_anything():
    tree = ast.parse(FIT_ALL.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")

    def lines(pred):
        return sorted(n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and pred(n.func))

    name = lambda fn: getattr(fn, "attr", getattr(fn, "id", ""))
    check = lines(lambda fn: name(fn) == "require_taught_outputs")
    train = lines(lambda fn: name(fn) == "train_net")
    write = lines(lambda fn: name(fn) in ("write_text", "savez", "mkdir"))
    assert check, "main が学習前に require_taught_outputs を呼んでいない（USER の正例が 0 件でも書き出してしまう）"
    assert train and write and check[0] < train[0] and check[-1] < write[0]


# ---------------------------------------------------------------- replay_gap の USER の指標（学習前に CPU で確かめる基準）
def _lp(n, user_from=None, blips=()):
    """4 出力の対数確率: 既定は WAIT。user_from 以降は USER。blips の tick だけ USER。"""
    out = np.full((n, 4), -9.0)
    out[:, 0] = 0.0
    for k in range(n):
        if (user_from is not None and k >= user_from) or k in blips:
            out[k] = [-9.0, -9.0, -9.0, 0.0]
    return out


def _row(onset=None, expect="stay", kind="initiative"):
    r = {"head": "gap", "gap_kind": kind, "expect": expect, "silence_from_ms": 0.0, "natural_after_s": None if expect == "stay" else 2.0}
    if onset is not None:
        r["user_onset_ms"] = onset
    return r


def _replay(rows, lps, confirm=1):
    f = _load_fit_all("replay_gap", "decide")
    val = [(r, None, None) for r in rows]
    return f.replay_gap(val, lps, 1.0, np.zeros(4), confirm)


def test_replay_gap_reports_user_hit_early_and_false_on_silence():
    n = 30
    rows = [_row(onset=1200.0), _row(onset=1200.0), _row(), _row()]
    lps = [_lp(n, user_from=4), _lp(n, user_from=1), _lp(n, blips=(2,)), _lp(n)]
    r = _replay(rows, lps)
    assert r["user_hit"] == 1.0                 # 利用者の行 2 本とも、onset 以降に USER が出る
    assert r["user_early"] == 0.5               # 1 本は onset の前（tick 1）から出ている
    assert r["user_false"] == 0.5               # 沈黙の 2 本のうち 1 本で USER が出る
    assert _replay(rows, lps, confirm=2)["user_false"] == 0.0, "確認 tick を満たさない 1 tick は出ない"


def test_replay_gap_keeps_the_speak_stay_numbers_and_ignores_user_for_them():
    n = 30
    rows = [_row(expect="speak"), _row()]
    lp = _lp(n)
    lp[10:, :] = [-9.0, 0.0, -9.0, -9.0]  # INITIATE
    r = _replay(rows, [lp, _lp(n)])
    assert (r["hit"], r["false"]) == (1.0, 0.0) and r["n"] == [1, 1]
    assert r["user_false"] == 0.0 and r["user_hit"] == 0.0  # 利用者の行がなければ 0（割り算で落ちない）


def test_user_false_limit_is_five_percent_and_is_part_of_the_gap_choice():
    f = _load_fit_all("USER_FALSE_MAX")
    assert f.USER_FALSE_MAX == 0.05
    tree = ast.parse(FIT_ALL.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert "USER_FALSE_MAX" in {n.id for n in ast.walk(main) if isinstance(n, ast.Name)}, "主関数が沈黙の USER の上限を使っていない"
    assert 4 == len(PR.HEAD_CLASSES[PR.GAP])


# ---------------------------------------------------------------- G3: 学習側にも時計・音量で USER を決める処理を足さない
def test_manifest_all_user_label_uses_no_clock_or_volume_names():
    tree = ast.parse((HEAD / "manifest_all.py").read_text(encoding="utf-8"))
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gap_labels"), None)
    assert fn is not None
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    assert "user_onset_ms" in names
    assert not [x for x in names if any(c in x.lower() for c in ("rms", "volume", "amplitude", "vad", "energy", "elapsed"))]
