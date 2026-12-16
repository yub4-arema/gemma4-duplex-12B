"""Bundle validation and bias parsing of `probe.py`: what a bad bundle or bias is refused for."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

for _p in (Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from option_c_fakes import random_member, write_bundle  # noqa: E402
from tofu_duplex.probe import OptionCProbe, parse_bias  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK  # noqa: E402


def _bundle(tmp: Path, arch: str, edit_spec=None, edit_weights=None, **config: object) -> Path:
    rng = np.random.default_rng(0)
    spec, weights = random_member(rng, arch)
    if edit_spec:
        edit_spec(spec)
    if edit_weights:
        edit_weights(weights)
    return write_bundle(tmp, [(spec, weights)], [(spec, weights)], **config)


def test_a_gru_head_may_be_a_plain_layer_or_the_second_layer_of_a_sequence(tmp_path: Path) -> None:
    def rename(w: dict) -> None:
        w["head.1.weight"], w["head.1.bias"] = w.pop("head.weight"), w.pop("head.bias")

    plain = OptionCProbe(_bundle(tmp_path / "a", "gru"))
    wrapped = OptionCProbe(_bundle(tmp_path / "b", "gru", edit_weights=rename))
    rng = np.random.default_rng(5)
    for _ in range(4):  # the same weights under another name must give the same scores
        frames = rng.standard_normal((6, 8)).astype(np.float32)
        a, b = plain.step_listening(frames), wrapped.step_listening(frames)
        assert a.keys() == b.keys() and all(a[k] == pytest.approx(b[k], abs=1e-6) for k in a)


@pytest.mark.parametrize("dilations", ([0, 2], [1], [1, 2, 3], []))
def test_a_tcn_needs_one_positive_dilation_per_convolution(tmp_path: Path, dilations: list[int]) -> None:
    with pytest.raises(ValueError, match="dilation"):
        OptionCProbe(_bundle(tmp_path, "tcn", edit_spec=lambda s: s.__setitem__("dilations", dilations)))


@pytest.mark.parametrize("arch", ("mlp", "gru", "tcn"))
def test_a_head_with_the_wrong_number_of_classes_or_bias_is_refused(tmp_path: Path, arch: str) -> None:
    key = "head.2" if arch == "mlp" else "head"

    def wrong_rows(w: dict) -> None:
        w[f"{key}.weight"] = w[f"{key}.weight"][:2]
        w[f"{key}.bias"] = w[f"{key}.bias"][:2]

    def wrong_bias(w: dict) -> None:
        w[f"{key}.bias"] = np.concatenate([w[f"{key}.bias"], w[f"{key}.bias"]])

    with pytest.raises(ValueError, match="classes"):
        OptionCProbe(_bundle(tmp_path / "rows", arch, edit_weights=wrong_rows))
    with pytest.raises(ValueError, match="classes"):
        OptionCProbe(_bundle(tmp_path / "bias", arch, edit_weights=wrong_bias))


@pytest.mark.parametrize("which", ("listening_bias", "playing_bias"))
@pytest.mark.parametrize("value", (float("inf"), float("nan")))
def test_a_calibration_bias_must_be_finite(tmp_path: Path, which: str, value: float) -> None:
    bundle = _bundle(tmp_path, "mlp")
    cfg = json.loads((bundle / "probe_config.json").read_text(encoding="utf-8"))
    cfg[which] = {"ACT_IDLE": 0.5, "ACT_LISTEN": value}
    (bundle / "probe_config.json").write_text(json.dumps(cfg), encoding="utf-8")  # json.dumps writes NaN/Infinity
    with pytest.raises(ValueError, match="finite"):
        OptionCProbe(bundle)


def test_a_finite_bias_is_kept_by_decision_id(tmp_path: Path) -> None:
    probe = OptionCProbe(_bundle(tmp_path, "mlp", listening_bias={"ACT_IDLE": 0.5, str(ACT_LISTEN): -1.0}))
    assert probe.listening_bias == {ACT_IDLE: 0.5, ACT_LISTEN: -1.0} and probe.playing_bias == {}


@pytest.mark.parametrize(
    "raw, expected",
    (
        (None, None),
        ({}, {}),
        ('{"ACT_SPEAK": 1.5}', {ACT_SPEAK: 1.5}),
        ({str(ACT_IDLE): 2}, {ACT_IDLE: 2.0}),
    ),
)
def test_bias_text_names_or_ids_become_decision_ids(raw, expected) -> None:
    assert parse_bias(raw) == expected


@pytest.mark.parametrize("raw", ("[1]", 3, {"ACT_NOPE": 1.0}, {"7": 1.0}, {"99999": 1.0}, {"idle": 1.0}))
def test_bias_that_is_not_a_known_decision_is_refused(raw) -> None:
    with pytest.raises(ValueError):
        parse_bias(raw)


def test_a_tcn_without_any_convolution_and_without_dilations_is_refused(tmp_path: Path) -> None:
    def no_convs(w: dict) -> None:
        for key in [k for k in w if k.startswith(("convs.", "norms."))]:
            del w[key]

    with pytest.raises(ValueError, match="dilation"):
        OptionCProbe(_bundle(tmp_path, "tcn", edit_spec=lambda s: s.__setitem__("dilations", []), edit_weights=no_convs))


def test_a_bundle_that_holds_a_pickled_object_is_refused_not_unpickled(tmp_path: Path) -> None:
    def add_object(w: dict) -> None:
        w["extra"] = np.array(["not a number"], dtype=object)

    with pytest.raises(ValueError, match="allow_pickle|pickle"):
        OptionCProbe(_bundle(tmp_path, "gru", edit_weights=add_object))
