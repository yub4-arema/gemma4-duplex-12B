"""probe.py: 判断ヘッド（Option C）。小さな合成バンドルで、モデルなしに確かめる。"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tofu_duplex import probe as PR
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD

D, H, H1 = 8, 6, 5


def member_weights(rng, prefix, blocks=1):
    w = lambda *s: rng.standard_normal(s).astype(np.float32) * 0.3
    return {
        f"{prefix}.body.0.weight": w(H, D * blocks), f"{prefix}.body.0.bias": w(H),
        f"{prefix}.body.1.weight": np.ones(H, np.float32), f"{prefix}.body.1.bias": np.zeros(H, np.float32),
        f"{prefix}.head.0.weight": w(H1, H), f"{prefix}.head.0.bias": w(H1),
        f"{prefix}.head.2.weight": w(3, H1), f"{prefix}.head.2.bias": w(3),
    }


def make_bundle(path, mode="last1", seed=0, **cfg_over):
    rng = np.random.default_rng(seed)
    blocks = PR.FEATURE_BLOCKS[mode]
    weights = {}
    heads = {}
    for st in PR.STATE_NAMES:
        weights.update(member_weights(rng, f"{st}.0", blocks))
        heads[st] = {"classes": list(PR.HEAD_CLASSES[st]), "members": [{"arch": "mlp", "norm": "ln", "hidden": H}]}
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


def test_scores_are_finite_and_keyed_by_state(probe):
    s = probe.step(PR.LISTENING, frames())
    assert set(s) == {ACT_IDLE, ACT_LISTEN, ACT_SPEAK} and all(np.isfinite(v) for v in s.values())
    p = probe.step_playing(frames())
    assert set(p) == {ACT_IDLE, ACT_LISTEN, ACT_YIELD}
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
