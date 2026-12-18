"""probe.py: 判断ヘッド（Option C）。小さな合成バンドルで、モデルなしに確かめる。"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tofu_duplex import probe as PR
from tofu_duplex import protocol as P
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, CONTROL_NAMES

D, H, H1 = 8, 6, 5


def member_weights(rng, prefix, blocks=1, n_out=3):
    w = lambda *s: rng.standard_normal(s).astype(np.float32) * 0.3
    return {
        f"{prefix}.body.0.weight": w(H, D * blocks), f"{prefix}.body.0.bias": w(H),
        f"{prefix}.body.1.weight": 1.0 + w(H), f"{prefix}.body.1.bias": w(H),  # 乱数（状態・種ごとに違う値。入れ替えの検査が定数に隠れない）
        f"{prefix}.head.0.weight": w(H1, H), f"{prefix}.head.0.bias": w(H1),
        f"{prefix}.head.2.weight": w(n_out, H1), f"{prefix}.head.2.bias": w(n_out),
    }


def make_bundle(path, mode="last1", seed=0, classes=None, **cfg_over):
    """`classes`: {状態: クラス名の並び}。省略すると今の HEAD_CLASSES。出力数はクラス数に合わせる。"""
    rng = np.random.default_rng(seed)
    blocks = PR.FEATURE_BLOCKS[mode]
    weights = {}
    heads = {}
    for st in (classes or PR.HEAD_CLASSES):
        cl = list((classes or PR.HEAD_CLASSES)[st])
        weights.update(member_weights(rng, f"{st}.0", blocks, n_out=len(cl)))
        heads[st] = {"classes": cl, "members": [{"arch": "mlp", "norm": "ln", "hidden": H}]}
    cfg = {"version": PR.BUNDLE_VERSION, "feature_mode": mode, "embedding_dim": D, "heads": heads, **cfg_over}
    path.mkdir(parents=True, exist_ok=True)
    (path / PR.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    np.savez(path / PR.WEIGHTS_FILE, **weights)
    return path


@pytest.fixture
def probe(tmp_path):
    return PR.OptionCProbe(make_bundle(tmp_path / "b"))


def frames(seed=0, n=6):
    return np.random.default_rng(seed).standard_normal((n, D)).astype(np.float32)


def ids_of(state):
    """HEAD_CLASSES の名前から決定語の ID を引く（クラスが増えても同じ書き方で確かめる）。"""
    return {tid for tid, name in CONTROL_NAMES.items() if name in PR.HEAD_CLASSES[state]}


def test_scores_are_finite_and_keyed_by_state(probe):
    s = probe.step(PR.LISTENING, frames())
    assert set(s) == ids_of(PR.LISTENING) >= {ACT_IDLE, ACT_LISTEN, ACT_SPEAK} and all(np.isfinite(v) for v in s.values())
    p = probe.step_playing(frames())
    assert set(p) == ids_of(PR.PLAYING) == {ACT_IDLE, ACT_LISTEN, ACT_YIELD}
    assert probe.step_listening(frames()).keys() == s.keys()


@pytest.mark.parametrize("mode", list(PR.FEATURE_BLOCKS))
def test_output_depends_only_on_embeddings_and_state(tmp_path, mode):
    a = PR.OptionCProbe(make_bundle(tmp_path / "a", mode))
    b = PR.OptionCProbe(make_bundle(tmp_path / "b", mode))
    for i in range(4):
        assert a.step(PR.LISTENING, frames(i)) == b.step(PR.LISTENING, frames(i))
    c = a.step(PR.LISTENING, frames(9))
    a.reset_state()
    a2 = [a.step(PR.LISTENING, frames(i)) for i in range(4)]
    b.reset_state()
    assert a2 == [b.step(PR.LISTENING, frames(i)) for i in range(4)]
    assert c is not None


def test_delta_mode_is_zero_on_first_tick_and_reset_clears_it(tmp_path):
    p = PR.OptionCProbe(make_bundle(tmp_path / "d", "pool6_mean_last_delta"))
    first = p.step(PR.LISTENING, frames(1))
    p.step(PR.LISTENING, frames(2))
    p.reset_state(PR.LISTENING)
    assert p.step(PR.LISTENING, frames(1)) == first


def test_non_finite_embeddings_give_nan_scores_not_a_decision(probe):
    bad = frames()
    bad[0, 0] = np.nan
    assert all(np.isnan(v) for v in probe.step(PR.LISTENING, bad).values())
    bad[0, 0] = np.inf
    assert all(np.isnan(v) for v in probe.step(PR.LISTENING, bad).values())


@pytest.mark.parametrize("shape", [(0, D), (3, D + 1), (D,)])
def test_bad_embedding_shape_is_rejected(probe, shape):
    with pytest.raises(ValueError):
        probe.step(PR.LISTENING, np.zeros(shape, dtype=np.float32))


def test_parse_bias():
    assert PR.parse_bias(None) is None
    assert PR.parse_bias({"ACT_IDLE": 2}) == {ACT_IDLE: 2.0}
    assert PR.parse_bias('{"15": -0.25}') == {ACT_YIELD: -0.25}
    for bad in ('{"ACT_FOO": 1}', "[1]", {"14x": 1}):
        with pytest.raises(ValueError):
            PR.parse_bias(bad)


def test_session_overrides_from_bundle(tmp_path):
    p = PR.OptionCProbe(make_bundle(
        tmp_path / "o", listening_bias={"ACT_IDLE": 1.5}, playing_bias={"ACT_YIELD": -0.5},
        logit_ema_alpha_listening=0.5, hysteresis={"onset_confirm_ticks": 2, "speak_confirm_ticks": 3, "yield_confirm_ticks": 4}))
    o = p.session_config_overrides()
    assert o["listening_bias"] == {ACT_IDLE: 1.5} and o["playing_bias"] == {ACT_YIELD: -0.5}
    assert o["logit_ema_alpha_listening"] == 0.5
    assert (o["speech_onset_confirm_ticks"], o["speak_confirm_ticks"], o["yield_confirm_ticks"]) == (2, 3, 4)
    from tofu_duplex.session import SessionConfig
    SessionConfig(**o)  # 受け取れる


@pytest.mark.parametrize("over", [
    {"version": 99}, {"feature_mode": "nope"}, {"logit_ema_alpha_listening": 0.0},
    {"logit_ema_alpha_playing": 1.5}, {"listening_bias": {"ACT_IDLE": float("inf")}},
])
def test_bad_bundle_config_is_rejected(tmp_path, over):
    d = make_bundle(tmp_path / "x")
    cfg = json.loads((d / PR.CONFIG_FILE).read_text(encoding="utf-8"))
    cfg.update(over)
    (d / PR.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        PR.OptionCProbe(d)


def test_nan_weights_and_wrong_classes_and_wrong_dim_are_rejected(tmp_path):
    d = make_bundle(tmp_path / "n")
    w = dict(np.load(d / PR.WEIGHTS_FILE))
    w["listening.0.body.0.bias"][0] = np.nan
    np.savez(d / PR.WEIGHTS_FILE, **w)
    with pytest.raises(ValueError):
        PR.OptionCProbe(d)

    d = make_bundle(tmp_path / "c")
    cfg = json.loads((d / PR.CONFIG_FILE).read_text(encoding="utf-8"))
    cfg["heads"]["listening"]["classes"] = ["ACT_IDLE", "ACT_SPEAK", "ACT_LISTEN"]
    (d / PR.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        PR.OptionCProbe(d)

    d = make_bundle(tmp_path / "e")
    cfg = json.loads((d / PR.CONFIG_FILE).read_text(encoding="utf-8"))
    cfg["embedding_dim"] = D + 2
    (d / PR.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        PR.OptionCProbe(d)


# ---------------------------------------------------------------- 統合プローブ（G4〜G6）: 状態ごとに有効な出力だけ
# 仕様（work/PLAN.md「統合プローブの設計」）:
#   聞き取り中 {IDLE, LISTEN, SPEAK, BACKCHANNEL} / 場の空き(GAP) {WAIT, INITIATE, CONTINUE} / 再生中 {IDLE, LISTEN, YIELD}
# 名前は protocol.ACT_BACKCHANNEL・ACT_WAIT・ACT_INITIATE・ACT_CONTINUE、probe.GAP。
def need(mod, name):
    assert hasattr(mod, name), f"{mod.__name__}.{name} がまだない（統合プローブの仕様）"
    return getattr(mod, name)


GAP_CLASSES = ("ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE", "ACT_USER")  # 4 つ目は利用者の声（tests/test_gap_user.py）
LISTEN4 = ("ACT_IDLE", "ACT_LISTEN", "ACT_SPEAK", "ACT_BACKCHANNEL")


def test_head_classes_of_the_integrated_probe():
    gap = need(PR, "GAP")
    assert PR.HEAD_CLASSES[PR.LISTENING] == LISTEN4
    assert PR.HEAD_CLASSES[gap] == GAP_CLASSES
    assert PR.HEAD_CLASSES[PR.PLAYING] == ("ACT_IDLE", "ACT_LISTEN", "ACT_YIELD")  # 再生中に相槌・話しかけは出ない
    assert tuple(PR.STATE_NAMES) == (PR.LISTENING, PR.PLAYING, gap)


def test_each_state_scores_only_its_own_outputs(tmp_path):
    gap = need(PR, "GAP")
    p = PR.OptionCProbe(make_bundle(tmp_path / "i"))
    keys = {st: set(p.step(st, frames())) for st in (PR.LISTENING, PR.PLAYING, gap)}
    assert keys[PR.LISTENING] == {ACT_IDLE, ACT_LISTEN, ACT_SPEAK, need(P, "ACT_BACKCHANNEL")}
    assert keys[gap] == {need(P, "ACT_WAIT"), need(P, "ACT_INITIATE"), need(P, "ACT_CONTINUE"), need(P, "ACT_USER")}
    assert keys[PR.PLAYING] == {ACT_IDLE, ACT_LISTEN, ACT_YIELD}
    # 相槌は聞き取り中にだけ、YIELD は再生中にだけある。
    assert need(P, "ACT_BACKCHANNEL") not in keys[PR.PLAYING] | keys[gap]
    assert ACT_YIELD not in keys[PR.LISTENING] | keys[gap]


def test_gap_head_output_depends_only_on_embeddings(tmp_path):
    gap = need(PR, "GAP")
    a = PR.OptionCProbe(make_bundle(tmp_path / "a", seed=3))
    b = PR.OptionCProbe(make_bundle(tmp_path / "b", seed=3))
    assert [a.step(gap, frames(i)) for i in range(5)] == [b.step(gap, frames(i)) for i in range(5)]
    a.reset_state(gap)
    b.reset_state()
    assert a.step(gap, frames(0)) == b.step(gap, frames(0))


def test_gap_state_has_no_clock_or_volume_input():
    import inspect

    gap = need(PR, "GAP")
    for fn in (PR.OptionCProbe.step, PR.OptionCProbe.reset_state):
        names = set(inspect.signature(fn).parameters) - {"self"}
        assert names <= {"state_name", "emb_frames"}, names  # 経過時間・音量・秒数を受け取る口が無い
    assert gap in PR.STATE_NAMES


def test_old_three_output_bundle_still_loads(tmp_path):
    """後方互換: 聞き取り 3 出力・場の空きなしの旧バンドル（v0.9.0 の option_c_v4 の形）がそのまま読める。"""
    old = {PR.LISTENING: ("ACT_IDLE", "ACT_LISTEN", "ACT_SPEAK"), PR.PLAYING: ("ACT_IDLE", "ACT_LISTEN", "ACT_YIELD")}
    p = PR.OptionCProbe(make_bundle(tmp_path / "old", classes=old))
    assert set(p.step(PR.LISTENING, frames())) == {ACT_IDLE, ACT_LISTEN, ACT_SPEAK}
    assert set(p.step(PR.PLAYING, frames())) == {ACT_IDLE, ACT_LISTEN, ACT_YIELD}
    # 場の空きのヘッドが無い旧バンドルは、GAP では常に WAIT（有限の値で、WAIT が圧倒的に高い）。別の状態の値を流用しない。
    g = p.step(need(PR, "GAP"), frames())
    assert set(g) == {need(P, "ACT_WAIT"), need(P, "ACT_INITIATE"), need(P, "ACT_CONTINUE")}
    assert all(np.isfinite(v) for v in g.values())
    assert max(g, key=g.get) == need(P, "ACT_WAIT") and g[need(P, "ACT_WAIT")] - max(v for k, v in g.items() if k != need(P, "ACT_WAIT")) > 10.0


def test_gap_head_with_wrong_classes_is_rejected(tmp_path):
    gap = need(PR, "GAP")
    for bad in (("ACT_WAIT", "ACT_CONTINUE", "ACT_INITIATE"), ("ACT_WAIT", "ACT_INITIATE"), ("ACT_IDLE", "ACT_INITIATE", "ACT_CONTINUE")):
        cl = {**PR.HEAD_CLASSES, gap: bad}
        with pytest.raises(ValueError):
            PR.OptionCProbe(make_bundle(tmp_path / "-".join(bad), classes=cl))


def test_session_overrides_accept_gap_bias(tmp_path):
    gap = need(PR, "GAP")
    p = PR.OptionCProbe(make_bundle(
        tmp_path / "g", gap_bias={"ACT_INITIATE": -1.0}, logit_ema_alpha_gap=0.6,
        hysteresis={"onset_confirm_ticks": 1, "speak_confirm_ticks": 1, "yield_confirm_ticks": 1,
                    "backchannel_confirm_ticks": 2, "initiate_confirm_ticks": 3, "continue_confirm_ticks": 4}))
    o = p.session_config_overrides()
    assert o["logit_ema_alpha_gap"] == 0.6
    assert (o["backchannel_confirm_ticks"], o["initiate_confirm_ticks"], o["continue_confirm_ticks"]) == (2, 3, 4)
    from tofu_duplex.session import SessionConfig

    SessionConfig(**o)  # 場の空きの bias を持ち込んでも SessionConfig が受け取る
    assert o["gap_bias"] == {need(P, "ACT_INITIATE"): -1.0}
    assert gap in PR.STATE_NAMES


def test_bundle_config_without_new_hysteresis_defaults_to_one_and_reserved_class_is_gone(tmp_path):
    p = PR.OptionCProbe(make_bundle(tmp_path / "d"))
    from tofu_duplex.session import SessionConfig

    c = SessionConfig(**p.session_config_overrides())
    assert (c.backchannel_confirm_ticks, c.initiate_confirm_ticks, c.continue_confirm_ticks) == (1, 1, 1)
    assert "ACT_BACKCHANNEL" not in sum((tuple(v) for v in getattr(PR, "RESERVED_CLASSES", {}).values()), ())  # 本物の出力になった
