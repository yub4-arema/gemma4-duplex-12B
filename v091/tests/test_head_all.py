"""台本（G4〜G8）を使う学習道具（synth_all.py・manifest_all.py の行→ラベル・fit.swap_head・fit_all.py）の仕様。実装より先のテスト。

work/PLAN.md「次: Gemini の台本を使う学習の仕様」。決めた名前（変えるなら先に test に連絡）:
  synth_all.concat_timeline(seg_ms, lead_ms) -> (seg_start_ms, seg_end_ms)
  synth_all.scene_timeline(last_role, lead_ms, speech_ms, silence_ms=10000.0) -> (silence_from_ms, total_ms)
  synth_all.ai_seg_starts_ms(ai_segments, chars_per_s=4.2) -> list[float]
  synth_all.barge_onset_ms(ai_segments, onset_seg, chars_per_s=4.2, lo_ms=300.0, hi_ms=6000.0) -> float
  manifest_all.row_labels(row) -> list[int]   （行の head で、聞き取り・場の空き・再生中のラベル関数に振り分ける）
  fit.swap_head が "listening"（4 出力）・"gap"・"playing" を差し替えられる
  fit_all.export_shared(body, heads) -> dict[str, ndarray]   （共有の幹を各状態へコピーして書き出す。numpy だけ）
"""
from __future__ import annotations

import ast
import copy
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tofu_duplex import probe as PR

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / "train" / "head"
sys.path.insert(0, str(HEAD))


def mod(name):
    assert (HEAD / f"{name}.py").is_file(), f"train/head/{name}.py がまだない（台本を使う学習の仕様）"
    return importlib.import_module(name)


# ---------------------------------------------------------------- synth_all: 合成の時間軸（判断ではなく、ラベルの入力）
def test_concat_timeline_puts_segments_back_to_back_after_the_lead():
    s = mod("synth_all")
    starts, ends = s.concat_timeline([900.0, 2100.0, 1200.0], 300.0)
    assert starts == [300.0, 1200.0, 3300.0] and ends == [1200.0, 3300.0, 4500.0]
    with pytest.raises(ValueError):
        s.concat_timeline([], 300.0)


def test_scene_timeline_matches_the_eval_scenes_and_does_not_depend_on_content():
    s = mod("synth_all")
    # 利用者が最後に話した場面: 話し終わり（lead + speech）から 10 秒の無音。model が最後なら全部が無音で silence_from は 0。
    assert s.scene_timeline("user", 600.0, 3000.0) == (3600.0, 13600.0)
    assert s.scene_timeline("model", 600.0, 3000.0) == (0.0, 10000.0)
    assert s.scene_timeline("model", 0.0, 0.0, silence_ms=5000.0) == (0.0, 5000.0)
    with pytest.raises(ValueError):
        s.scene_timeline("nobody", 0.0, 0.0)


def test_barge_onset_is_the_chars_estimate_of_the_ai_part_clipped_to_the_range():
    s = mod("synth_all")
    segs = ["こんにちは、", "今日はいい天気ですね、", "散歩に行きましょう。"]
    starts = s.ai_seg_starts_ms(segs)
    assert starts == pytest.approx([0.0, 6 / 4.2 * 1000.0, 17 / 4.2 * 1000.0])
    assert s.barge_onset_ms(segs, 1) == pytest.approx(6 / 4.2 * 1000.0)
    assert s.barge_onset_ms(["あ", "い", "う。"], 1) == 300.0  # 短すぎる区間の前は 0.3 秒に寄せる
    assert s.barge_onset_ms(["あ" * 40 + "、", "い、", "う。"], 1) == 6000.0  # 長すぎれば 6 秒
    for bad in (0, 2, 3, -1):  # 先頭と最後の区切りは選べない
        with pytest.raises(ValueError):
            s.barge_onset_ms(segs, bad)
    assert s.barge_onset_ms(segs, 1, chars_per_s=6.0) < s.barge_onset_ms(segs, 1, chars_per_s=3.0)


# ---------------------------------------------------------------- 行 → ラベル
def test_row_labels_dispatches_by_head_and_uses_script_values_only():
    ma = mod("manifest_all")
    import manifest as M

    listening = {"head": "listening", "n_ticks": 40, "lead_ms": 240.0, "end_ms": 7500.0, "reply": True, "bc_ms": [3000.0]}
    assert ma.row_labels(listening) == ma.listening_labels(40, 240.0, 7500.0, True, bc_ms=[3000.0])
    assert ma.row_labels({**listening, "bc_ms": []}) == M.labels(40, 240.0, 7500.0, True)
    gap = {"head": "gap", "n_ticks": 30, "silence_from_ms": 2400.0, "expect": "speak", "natural_after_s": 3.5, "gap_kind": "initiative"}
    assert ma.row_labels(gap) == ma.gap_labels(30, 2400.0, "speak", 3.5, "initiative")
    assert ma.row_labels({**gap, "expect": "stay", "natural_after_s": None}) == [0] * 30
    play = {"head": "playing", "n_ticks": 10, "lead_ms": 1200.0, "label_kind": "backchannel"}  # 割り込み（yield）の行は test_head_regularization.py
    assert ma.row_labels(play) == M.labels_playing(10, 1200.0, "backchannel", 0)
    assert ma.row_labels({**play, "shift_ticks": 1}) == M.labels_playing(10, 1200.0, "backchannel", 1)
    with pytest.raises(ValueError):
        ma.row_labels({**play, "head": "nod"})
    # 行に文・話者・無音の長さがあっても、ラベルは変わらない
    noisy = {**gap, "text": "待って", "speaker": "spk_tr_9", "silence_ms": 999999.0}
    assert ma.row_labels(noisy) == ma.row_labels(gap)


# ---------------------------------------------------------------- fit.swap_head: 3 状態すべて
def _load(path, *names):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    have = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert set(names) <= have, f"{path.name} に {sorted(set(names) - have)} がまだない"
    code = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], [])
    ns = {"np": np, "copy": copy}
    exec(compile(code, path.name, "exec"), ns)
    return types.SimpleNamespace(**{n: ns[n] for n in names})


GAP = ("ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE")


def test_swap_head_can_replace_the_four_output_listening_head_and_the_gap_head(tmp_path):
    from test_probe import make_bundle

    assert hasattr(PR, "GAP"), "probe.GAP がまだない"
    fit = _load(HEAD / "fit.py", "swap_head")
    base = make_bundle(tmp_path / "b", seed=1)
    cfg = json.loads((base / PR.CONFIG_FILE).read_text(encoding="utf-8"))
    w = dict(np.load(base / PR.WEIGHTS_FILE))
    new = make_bundle(tmp_path / "n", seed=2)
    ncfg = json.loads((new / PR.CONFIG_FILE).read_text(encoding="utf-8"))
    nw = dict(np.load(new / PR.WEIGHTS_FILE))
    for state in (PR.LISTENING, PR.GAP, PR.PLAYING):
        c2, w2 = fit.swap_head(cfg, w, state, ncfg["heads"][state], {k: v for k, v in nw.items() if k.startswith(state + ".")})
        assert c2["heads"][state]["classes"] == list(PR.HEAD_CLASSES[state])
        for k, v in w.items():
            same = np.array_equal(w2[k], v)
            assert same != k.startswith(state + "."), (state, k)  # その状態の重みだけが入れ替わる
        assert {s: c2["heads"][s] for s in cfg["heads"] if s != state} == {s: cfg["heads"][s] for s in cfg["heads"] if s != state}
    bad = list(PR.HEAD_CLASSES[PR.LISTENING])[:3]  # 4 出力であるべき聞き取りヘッドに 3 出力は入れない
    with pytest.raises(ValueError):
        fit.swap_head(cfg, w, PR.LISTENING, {**ncfg["heads"][PR.LISTENING], "classes": bad}, {k: v for k, v in nw.items() if k.startswith("listening.")})


# ---------------------------------------------------------------- 統合版: 共有の幹を各状態へコピーして書き出す
def test_export_shared_copies_the_trunk_into_every_state_and_keeps_the_output_layers_apart(tmp_path):
    from test_probe import D, H, H1, make_bundle

    fit_all = mod("fit_all")
    exp = _load(HEAD / "fit_all.py", "export_shared").export_shared
    rng = np.random.default_rng(0)
    body = {0: {"body.0.weight": rng.standard_normal((H, D)).astype(np.float32), "body.0.bias": rng.standard_normal(H).astype(np.float32),
                "body.1.weight": np.ones(H, np.float32), "body.1.bias": np.zeros(H, np.float32)}}
    heads = {st: {0: {"head.0.weight": rng.standard_normal((H1, H)).astype(np.float32), "head.0.bias": rng.standard_normal(H1).astype(np.float32),
                      "head.2.weight": rng.standard_normal((len(PR.HEAD_CLASSES[st]), H1)).astype(np.float32),
                      "head.2.bias": rng.standard_normal(len(PR.HEAD_CLASSES[st])).astype(np.float32)}} for st in PR.STATE_NAMES}
    w = exp(body, heads)
    for st in PR.STATE_NAMES:
        for name, arr in body[0].items():
            assert np.array_equal(w[f"{st}.0.{name}"], arr)
            assert w[f"{st}.0.{name}"] is not arr and not np.shares_memory(w[f"{st}.0.{name}"], arr)  # 参照ではなくコピー
        assert np.array_equal(w[f"{st}.0.head.2.weight"], heads[st][0]["head.2.weight"])
    assert not np.array_equal(w["listening.0.head.0.weight"], w["gap.0.head.0.weight"])
    # 書き出した重みは、分割版と同じ形式のバンドルとして、そのまま読める
    d = make_bundle(tmp_path / "x")
    np.savez(d / PR.WEIGHTS_FILE, **w)
    p = PR.OptionCProbe(d)
    assert set(p.step(PR.GAP, np.zeros((6, D), np.float32))) and set(p.step(PR.LISTENING, np.zeros((6, D), np.float32)))
    assert hasattr(fit_all, "export_shared")
