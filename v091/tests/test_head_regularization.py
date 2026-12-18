"""決定の 2 番（A1_decision.md）: fit_all の正則化と、PLAYING の割り込みの最初の 1 tick の ignore。実装より先のテスト。

決めた名前（変えるなら先に test に連絡）:
  fit_all の定数（数値・タプルの代入だけ。torch なしで AST から読む）
    INPUT_DROPOUT_RANGE = (0.3, 0.5)   DEFAULT_INPUT_DROPOUT = 0.3
    BOTTLENECK_RANGE = (64, 128)       DEFAULT_BOTTLENECK = 96      （GRU と本体の線形層の出力次元 = ランタイムの config の hidden）
    NOISE_REL_RANGE = (0.05, 0.17)     DEFAULT_NOISE_REL = 0.10     （相対 L2。特徴 1 tick の L2 に対する割合）
    DEFAULT_WEIGHT_DECAY = 0.05        WEIGHT_DECAY_MAX = 1.0       （0 < wd <= 1）
  fit_all.check_reg(input_dropout, bottleneck, noise_rel, weight_decay) -> None   範囲外は ValueError（引数名を含める）
  fit_all.add_feature_noise(x: np.ndarray [.., 2D], rel, rng) -> 新しい配列   最後の軸のベクトルごとに ||noise|| = rel * ||x||。0 のベクトルは 0 のまま。
  fit_all.member_spec(bottleneck) -> {"arch": "gru", "norm": "ln", "hidden": bottleneck}   probe_config.json のメンバー
  fit_all.build_net(states, bottleneck=, input_dropout=, noise_rel=)   noise_rel は net.training のときだけ forward で加える
  fit_all.train_net(..., *, bottleneck=, input_dropout=, noise_rel=, weight_decay=)   weight_decay は AdamW へ
  CLI: --input-dropout --bottleneck --noise-rel --weight-decay（既定は上の DEFAULT_*）
  manifest_all.IGNORE = -100。playing の yield 行は、話し始めの tick（(n+1)*240 が lead_ms を超える最初の tick）を IGNORE、次の tick から YIELD。
"""
from __future__ import annotations

import ast
import copy
import json
import types

import numpy as np
import pytest

from test_head_all import HEAD, mod
from tofu_duplex import probe as PR

FIT_ALL = HEAD / "fit_all.py"
CONSTS = ("INPUT_DROPOUT_RANGE", "DEFAULT_INPUT_DROPOUT", "BOTTLENECK_RANGE", "DEFAULT_BOTTLENECK", "NOISE_REL_RANGE", "DEFAULT_NOISE_REL",
          "DEFAULT_WEIGHT_DECAY", "WEIGHT_DECAY_MAX")


def _load(*names):
    """fit_all.py の関数と定数だけを取り出す（torch を読まない）。"""
    tree = ast.parse(FIT_ALL.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) or (isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.Tuple)))]
    ns = {"np": np, "copy": copy}
    exec(compile(ast.Module(keep, []), "fit_all.py", "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, f"fit_all.py に {missing} がまだない"
    return types.SimpleNamespace(**{n: ns[n] for n in names})


# ---------------------------------------------------------------- 設定の既定値と範囲
def test_defaults_are_inside_the_ranges_and_ranges_match_the_decision():
    f = _load(*CONSTS)
    assert f.INPUT_DROPOUT_RANGE == (0.3, 0.5) and f.BOTTLENECK_RANGE == (64, 128) and f.NOISE_REL_RANGE == (0.05, 0.17)
    assert f.INPUT_DROPOUT_RANGE[0] <= f.DEFAULT_INPUT_DROPOUT <= f.INPUT_DROPOUT_RANGE[1]
    assert f.BOTTLENECK_RANGE[0] <= f.DEFAULT_BOTTLENECK <= f.BOTTLENECK_RANGE[1]
    assert f.NOISE_REL_RANGE[0] <= f.DEFAULT_NOISE_REL <= f.NOISE_REL_RANGE[1]
    assert 0.01 < f.DEFAULT_WEIGHT_DECAY <= f.WEIGHT_DECAY_MAX == 1.0  # 今の 0.01 より強める


def test_check_reg_accepts_the_defaults_and_the_range_ends():
    f = _load("check_reg", *CONSTS)
    f.check_reg(f.DEFAULT_INPUT_DROPOUT, f.DEFAULT_BOTTLENECK, f.DEFAULT_NOISE_REL, f.DEFAULT_WEIGHT_DECAY)
    f.check_reg(0.3, 64, 0.05, 0.001)
    f.check_reg(0.5, 128, 0.17, 1.0)


@pytest.mark.parametrize("bad,name", [
    (dict(input_dropout=0.29), "input_dropout"), (dict(input_dropout=0.51), "input_dropout"), (dict(input_dropout=0.0), "input_dropout"),
    (dict(bottleneck=63), "bottleneck"), (dict(bottleneck=129), "bottleneck"), (dict(bottleneck=96.5), "bottleneck"),
    (dict(noise_rel=0.0), "noise_rel"), (dict(noise_rel=0.04), "noise_rel"), (dict(noise_rel=0.18), "noise_rel"),
    (dict(weight_decay=0.0), "weight_decay"), (dict(weight_decay=-0.1), "weight_decay"), (dict(weight_decay=1.5), "weight_decay"),
    (dict(noise_rel=float("nan")), "noise_rel"), (dict(input_dropout=float("nan")), "input_dropout"),
])
def test_check_reg_refuses_out_of_range_values_and_names_the_argument(bad, name):
    f = _load("check_reg", *CONSTS)
    ok = dict(input_dropout=f.DEFAULT_INPUT_DROPOUT, bottleneck=f.DEFAULT_BOTTLENECK, noise_rel=f.DEFAULT_NOISE_REL, weight_decay=f.DEFAULT_WEIGHT_DECAY)
    with pytest.raises(ValueError, match=name):
        f.check_reg(**{**ok, **bad})


def test_main_exposes_the_four_options_with_the_defaults():
    src = FIT_ALL.read_text(encoding="utf-8")
    tree = ast.parse(src)
    opts = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument" and n.args and isinstance(n.args[0], ast.Constant):
            opts[n.args[0].value] = {k.arg: k.value for k in n.keywords}
    want = {"--input-dropout": "DEFAULT_INPUT_DROPOUT", "--bottleneck": "DEFAULT_BOTTLENECK", "--noise-rel": "DEFAULT_NOISE_REL", "--weight-decay": "DEFAULT_WEIGHT_DECAY"}
    for flag, const in want.items():
        assert flag in opts, f"fit_all に {flag} がまだない"
        d = opts[flag].get("default")
        assert isinstance(d, ast.Name) and d.id == const, f"{flag} の既定は定数 {const} から取る（数値の直書きにしない）"
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    called = {n.func.id for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert {"check_reg", "member_spec"} <= called, "主関数が check_reg（学習前に範囲を確かめる）と member_spec（config の hidden）を使っていない"


def test_member_spec_writes_the_bottleneck_as_the_runtime_hidden():
    f = _load("member_spec")
    assert f.member_spec(64) == {"arch": "gru", "norm": "ln", "hidden": 64}


# ---------------------------------------------------------------- ガウスノイズ（相対 L2）
def test_feature_noise_has_the_relative_l2_per_tick_vector_and_is_new_and_reproducible():
    f = _load("add_feature_noise")
    x = np.random.default_rng(0).standard_normal((3, 5, 64)).astype(np.float32) * 3.0
    keep = x.copy()
    for rel in (0.05, 0.10, 0.17):
        y = f.add_feature_noise(x, rel, np.random.default_rng(1))
        ratio = np.linalg.norm(y - x, axis=-1) / np.linalg.norm(x, axis=-1)
        assert np.allclose(ratio, rel, rtol=1e-3), (rel, ratio.min(), ratio.max())
        assert np.array_equal(f.add_feature_noise(x, rel, np.random.default_rng(1)), y)  # 同じ乱数なら同じ
    assert np.array_equal(x, keep) and f.add_feature_noise(x, 0.1, np.random.default_rng(1)) is not x  # 入力は書き換えない
    assert not np.array_equal(f.add_feature_noise(x, 0.1, np.random.default_rng(1)), f.add_feature_noise(x, 0.1, np.random.default_rng(2)))
    assert np.array_equal(f.add_feature_noise(x, 0.0, np.random.default_rng(1)), x)


def test_feature_noise_leaves_padding_ticks_at_zero():
    f = _load("add_feature_noise")
    x = np.zeros((2, 4, 16), np.float32)
    x[:, :2] = 1.0
    y = f.add_feature_noise(x, 0.1, np.random.default_rng(0))
    assert (y[:, 2:] == 0).all() and not np.array_equal(y[:, :2], x[:, :2])  # 詰め物の tick に信号を作らない


# ---------------------------------------------------------------- torch が要るもの（torch がない環境では飛ばす。gpu 側で回す）
def _torch():
    return pytest.importorskip("torch")


def _x(torch, t=5, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((2, t, 7680)).astype(np.float32))


def test_noise_and_dropout_act_only_in_train_mode_and_eval_is_deterministic():
    torch = _torch()
    fa = mod("fit_all")
    net = fa.build_net(["playing"], bottleneck=64, input_dropout=0.5, noise_rel=0.17)
    x = _x(torch)
    net.eval()
    with torch.no_grad():
        a, b = net(x, "playing"), net(x, "playing")
    assert torch.equal(a, b)  # 推論・検証の再生は決定的
    clean = fa.build_net(["playing"], bottleneck=64, input_dropout=0.3, noise_rel=0.05)
    clean.load_state_dict(net.state_dict())
    clean.eval()
    with torch.no_grad():
        assert torch.equal(clean(x, "playing"), a)  # eval では dropout・noise の設定が出力に出ない
    net.train()
    with torch.no_grad():
        assert not torch.equal(net(x, "playing"), net(x, "playing"))  # 学習中は揺れる


def test_ensemble_lp_used_for_validation_and_bias_choice_is_deterministic():
    torch = _torch()
    fa = mod("fit_all")
    net = fa.build_net(["gap"], bottleneck=96, input_dropout=0.4, noise_rel=0.1)
    net.train()  # 学習から戻し忘れても、検証の再生ではノイズを入れない（ensemble_lp が eval にする）
    x = _x(torch)[0]
    assert np.array_equal(fa.ensemble_lp([net], x, "gap", "cpu"), fa.ensemble_lp([net], x, "gap", "cpu"))


def test_exported_arrays_do_not_depend_on_the_noise_and_dropout_settings():
    torch = _torch()
    fa = mod("fit_all")
    a = fa.build_net(["gap"], bottleneck=64, input_dropout=0.5, noise_rel=0.17)
    b = fa.build_net(["gap"], bottleneck=64, input_dropout=0.3, noise_rel=0.05)
    b.load_state_dict(a.state_dict())
    ta, ha = fa.net_arrays(a)
    tb, hb = fa.net_arrays(b)
    assert ta.keys() == tb.keys() and ha.keys() == hb.keys()
    assert all(np.array_equal(ta[k], tb[k]) for k in ta)  # 設定は書き出す重みに残らない


@pytest.mark.parametrize("bottleneck", [64, 96, 128])
def test_exported_bundle_is_read_by_the_runtime_and_matches_torch_eval(tmp_path, bottleneck):
    torch = _torch()
    import torch.nn.functional as F

    fa = mod("fit_all")
    states = list(PR.STATE_NAMES)
    torch.manual_seed(0)
    nets = [fa.build_net(states, bottleneck=bottleneck, input_dropout=0.4, noise_rel=0.1).eval()]
    parts = [fa.net_arrays(n) for n in nets]
    w = fa.export_shared({i: p[0] for i, p in enumerate(parts)}, {s: {i: p[1][s] for i, p in enumerate(parts)} for s in states})
    cfg = {"version": PR.BUNDLE_VERSION, "feature_mode": "pool6_mean_last", "embedding_dim": 3840,
           "heads": {s: {"classes": list(PR.HEAD_CLASSES[s]), "members": [fa.member_spec(bottleneck)]} for s in states}}
    (tmp_path / PR.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    np.savez(tmp_path / PR.WEIGHTS_FILE, **w)
    assert w["gap.0.gru.weight_ih_l0"].shape == (3 * bottleneck, bottleneck) and w["gap.0.body.0.weight"].shape == (bottleneck, 7680)
    probe = PR.OptionCProbe(tmp_path)  # 読めること
    rng = np.random.default_rng(3)
    ticks = [rng.standard_normal((4, 3840)).astype(np.float32) for _ in range(3)]
    for s in states:
        probe.reset_state(s)
        got = np.array([[v for _, v in sorted(probe.step(s, fr).items())] for fr in ticks])
        feats = np.stack([np.concatenate([fr.mean(0), fr[-1]]) for fr in ticks])
        with torch.no_grad():
            want = F.log_softmax(nets[0](torch.from_numpy(feats)[None], s)[0], dim=-1).numpy()
        assert np.allclose(got, want, atol=2e-3), (s, np.abs(got - want).max())


def test_weight_decay_and_input_dropout_reach_the_optimizer_and_net(monkeypatch):
    torch = _torch()
    fa = mod("fit_all")
    seen = {}
    real = torch.optim.AdamW

    def spy(params, **kw):
        seen.update(kw)
        return real(params, **kw)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    rows = [({"head": "playing", "id": f"r{i}"}, torch.randn(4, 7680), torch.tensor([0, 0, 2, 2])) for i in range(4)]
    weights = {"playing": torch.ones(3)}
    net = fa.train_net(rows, ["playing"], 1, 1, "cpu", weights, bottleneck=64, input_dropout=0.4, noise_rel=0.1, weight_decay=0.07)
    assert seen["weight_decay"] == 0.07
    assert not net.training  # 返すのは eval
    drops = [m.p for m in net.modules() if isinstance(m, torch.nn.Dropout)]
    assert 0.4 in drops  # 入力の dropout


def test_out_of_range_settings_are_refused_before_any_training():
    torch = _torch()
    fa = mod("fit_all")
    for kw in (dict(bottleneck=32), dict(input_dropout=0.9), dict(noise_rel=0.5)):
        with pytest.raises(ValueError):
            fa.build_net(["playing"], **kw)


# ---------------------------------------------------------------- PLAYING: 割り込みの話し始めの最初の 1 tick を損失から外す
IDLE, LISTEN, YIELD = 0, 1, 2


def _play(**kw):
    return {"head": "playing", "n_ticks": 10, "lead_ms": 1200.0, "label_kind": "yield", **kw}


@pytest.mark.parametrize("shift", [0, 1])
def test_yield_row_ignores_the_onset_tick_and_yields_from_the_next(shift):
    ma = mod("manifest_all")
    assert ma.IGNORE == -100
    n0 = int(1200.0 // 240.0)  # (n + 1) * 240 が lead_ms を超える最初の tick
    want = [IDLE] * n0 + [ma.IGNORE] + [YIELD] * (10 - n0 - 1)
    assert ma.row_labels(_play(shift_ticks=shift)) == want  # load_rows の既定の shift 1 でも、shift 0 でも同じ（YIELD は 2 tick 目から）


def test_yield_onset_on_the_last_tick_is_only_ignored_and_a_late_onset_is_all_idle():
    ma = mod("manifest_all")
    assert ma.row_labels(_play(n_ticks=6, lead_ms=1300.0)) == [IDLE] * 5 + [ma.IGNORE]
    assert ma.row_labels(_play(lead_ms=9000.0)) == [IDLE] * 10
    assert ma.row_labels(_play(lead_ms=None)) == [IDLE] * 10


@pytest.mark.parametrize("shift", [0, 1])
def test_backchannel_and_ambient_rows_are_as_before_and_never_ignored(shift):
    ma = mod("manifest_all")
    import manifest as M

    for kind in ("backchannel", "ambient"):
        y = ma.row_labels(_play(label_kind=kind, shift_ticks=shift))
        assert y == M.labels_playing(10, 1200.0, kind, shift) and ma.IGNORE not in y
    assert ma.row_labels(_play(label_kind="backchannel", shift_ticks=shift))[-1] == LISTEN  # 相槌は止まってはいけない


def test_playing_labels_follow_the_scene_value_only_and_manifest_labels_playing_is_untouched():
    ma = mod("manifest_all")
    import inspect
    import manifest as M

    assert ma.row_labels(_play(text="待って", speaker="s1", silence_ms=9999.0)) == ma.row_labels(_play())
    assert list(inspect.signature(M.labels_playing).parameters) == ["n_ticks", "lead_ms", "kind", "shift_ticks"]
    assert M.labels_playing(10, 1200.0, "yield", 1) == [IDLE] * 6 + [YIELD] * 4  # ignore は manifest_all の行ラベルだけで行う
