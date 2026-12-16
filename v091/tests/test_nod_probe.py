"""The nod head of `probe.py` (`v091/docs/04-nod.md` section 1): what a bundle with or without `heads.nod` must do.

Everything is judged from the probe's public answers: the mean of the members' raw outputs, the state that a bad
input leaves alone, the state that `reset_state` clears, and the listening / playing scores that the nod head
must never change.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

for _p in (Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from option_c_fakes import DIM, constant_nod_member, nod_member, random_member, readout_member, write_bundle  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402

MODES = {"last1": 1, "pool6_mean_last_delta": 3}


def _frames(seed: int, n: int = 6) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [(2.0 * rng.standard_normal((6, DIM))).astype(np.float32) for _ in range(n)]


def _bundle(path: Path, nod, threshold: float | None = 0.5, mode: str = "last1", seed: int = 0, **config) -> Path:
    """Listening and playing members depend on `seed` and `mode` only, so a bundle with `nod=None` is the same minus the head."""
    rng = np.random.default_rng(seed)
    blocks = MODES[mode]
    listening = [random_member(rng, "gru", blocks=blocks, out_scale=0.6), random_member(rng, "mlp", blocks=blocks)]
    playing = [random_member(rng, "tcn", blocks=blocks, out_scale=0.6)]
    extra = {} if (nod is None or threshold is None) else {"nod_threshold": threshold}
    return write_bundle(path, listening, playing, feature_mode=mode, nod=nod, **extra, **config)


def _stream_nod(probe: OptionCProbe, frames: list[np.ndarray]) -> list[float]:
    return [probe.step_nod(f) for f in frames]


# --------------------------------------------------------------------------- with and without the head
def test_a_bundle_without_a_nod_head_has_no_threshold_and_no_nod_value(tmp_path: Path) -> None:
    probe = OptionCProbe(_bundle(tmp_path, None))
    assert probe.nod_threshold is None
    assert probe.step_nod(_frames(1)[0]) is None


def test_a_bundle_with_a_nod_head_reports_its_threshold_and_answers_a_float(tmp_path: Path) -> None:
    probe = OptionCProbe(_bundle(tmp_path, [constant_nod_member(0.25)], threshold=0.375))
    assert probe.nod_threshold == pytest.approx(0.375)
    value = probe.step_nod(_frames(1)[0])
    assert isinstance(value, float) and value == pytest.approx(0.25, abs=1e-6)


@pytest.mark.parametrize("threshold", ("missing", float("nan"), float("inf"), float("-inf")))
def test_a_nod_head_needs_a_finite_threshold(tmp_path: Path, threshold) -> None:
    given = None if threshold == "missing" else threshold
    with pytest.raises(ValueError):
        OptionCProbe(_bundle(tmp_path, [constant_nod_member(0.0)], threshold=given))


@pytest.mark.parametrize("classes", (["ACT_IDLE"], ["NOD", "NOD"], [], ["ACT_IDLE", "ACT_LISTEN", "ACT_SPEAK"], ["nod"]))
def test_a_nod_head_must_name_exactly_the_class_nod(tmp_path: Path, classes: list[str]) -> None:
    bundle = _bundle(tmp_path, [constant_nod_member(0.0)])
    cfg = json.loads((bundle / "probe_config.json").read_text(encoding="utf-8"))
    cfg["heads"]["nod"]["classes"] = classes
    (bundle / "probe_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        OptionCProbe(bundle)


# --------------------------------------------------------------------------- the value
@pytest.mark.parametrize("values", ([0.75], [-2.0, 5.0], [0.3, 1.1, -0.9, 4.0]))
def test_the_nod_value_is_the_plain_mean_of_the_members_outputs_without_softmax(tmp_path: Path, values: list[float]) -> None:
    probe = OptionCProbe(_bundle(tmp_path, [constant_nod_member(v) for v in values]))
    for f in _frames(2, 3):
        assert probe.step_nod(f) == pytest.approx(sum(values) / len(values), abs=1e-5)


@pytest.mark.parametrize("mode", sorted(MODES))
def test_a_mixed_ensemble_answers_the_mean_of_its_members_each_streamed_alone(tmp_path: Path, mode: str) -> None:
    rng = np.random.default_rng(11)
    blocks = MODES[mode]
    members = [nod_member(rng, arch, norm=norm, blocks=blocks, out_scale=2.0) for arch, norm in (("mlp", "ln"), ("gru", "l2"), ("tcn", "zs"), ("gru", "ln"))]
    together = OptionCProbe(_bundle(tmp_path / "all", members, mode=mode))
    alone = [OptionCProbe(_bundle(tmp_path / f"m{i}", [m], mode=mode)) for i, m in enumerate(members)]
    frames = _frames(3, 8)
    got = _stream_nod(together, frames)
    want = np.mean([_stream_nod(p, frames) for p in alone], axis=0)
    assert np.allclose(got, want, atol=1e-5)
    assert np.ptp(got) > 1e-3, "the head must depend on what it hears, or this check proves nothing"


# --------------------------------------------------------------------------- non-finite input
@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
@pytest.mark.parametrize("arch", ("gru", "tcn", "mlp"))
def test_a_non_finite_input_answers_nan_and_leaves_the_state_as_it_was(tmp_path: Path, arch: str, bad: float, mode: str) -> None:
    rng = np.random.default_rng(5)
    member = nod_member(rng, arch, blocks=MODES[mode], out_scale=2.0)
    bundle = _bundle(tmp_path, [member], mode=mode)
    frames = _frames(4, 6)
    poisoned = frames[2].copy()
    poisoned[3, 2] = bad
    probe, clean = OptionCProbe(bundle), OptionCProbe(bundle)
    got = [probe.step_nod(f) for f in frames[:2]]
    assert math.isnan(probe.step_nod(poisoned))
    got += [probe.step_nod(f) for f in frames[3:]]
    want = [clean.step_nod(f) for f in frames[:2]] + [clean.step_nod(f) for f in frames[3:]]
    assert got == want  # exactly: the poisoned tick must not have touched the state


def test_a_non_finite_input_leaves_the_listening_scores_alone_too(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, [nod_member(np.random.default_rng(6), "gru")])
    frames = _frames(7, 4)
    bad = frames[1].copy()
    bad[0, 0] = np.nan
    with_bad, without = OptionCProbe(bundle), OptionCProbe(bundle)
    with_bad.step_listening(frames[0])
    with_bad.step_nod(frames[0])
    assert math.isnan(with_bad.step_nod(bad))
    without.step_listening(frames[0])
    without.step_nod(frames[0])
    assert with_bad.step_listening(frames[2]) == without.step_listening(frames[2])


# --------------------------------------------------------------------------- reset_state
@pytest.mark.parametrize("mode", sorted(MODES))
def test_reset_state_forgets_the_nod_state_for_listening_and_for_all_but_not_for_playing(tmp_path: Path, mode: str) -> None:
    rng = np.random.default_rng(8)
    bundle = _bundle(tmp_path, [nod_member(rng, "gru", blocks=MODES[mode], out_scale=2.0), nod_member(rng, "tcn", blocks=MODES[mode], out_scale=2.0)], mode=mode)
    frames = _frames(9, 4)
    fresh = _stream_nod(OptionCProbe(bundle), frames)
    assert fresh[0] != pytest.approx(fresh[2], abs=1e-4), "the head must be stateful for this check to mean anything"

    def after(reset: tuple) -> list[float]:
        probe = OptionCProbe(bundle)
        _stream_nod(probe, frames[:2])
        for name in reset:
            probe.reset_state(*name)
        return _stream_nod(probe, frames[2:])

    assert after([("listening",)]) == pytest.approx(_stream_nod(OptionCProbe(bundle), frames[2:]), abs=0)
    assert after([()]) == pytest.approx(_stream_nod(OptionCProbe(bundle), frames[2:]), abs=0)
    assert after([("playing",)]) == pytest.approx(fresh[2:], abs=0)


def test_playing_steps_do_not_move_the_nod_state(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, [nod_member(np.random.default_rng(12), "gru", out_scale=2.0)])
    frames = _frames(13, 5)
    plain = _stream_nod(OptionCProbe(bundle), frames)
    probe = OptionCProbe(bundle)
    mixed = []
    for f in frames:
        probe.step_playing(f)
        mixed.append(probe.step_nod(f))
    assert mixed == plain


# --------------------------------------------------------------------------- what the head must not change
@pytest.mark.parametrize("mode", sorted(MODES))
def test_the_scores_of_step_are_the_same_with_and_without_the_nod_head(tmp_path: Path, mode: str) -> None:
    rng = np.random.default_rng(14)
    head = [nod_member(rng, "gru", blocks=MODES[mode]), nod_member(rng, "mlp", blocks=MODES[mode])]
    plain = OptionCProbe(_bundle(tmp_path / "plain", None, mode=mode))
    nodding = OptionCProbe(_bundle(tmp_path / "nod", head, mode=mode))
    for i, f in enumerate(_frames(15, 8)):
        nodding.step_nod(f)  # called in between: it must not leak into the other heads
        assert nodding.step("listening", f) == plain.step("listening", f)
        assert nodding.step("playing", f) == plain.step("playing", f)
        if i == 4:
            nodding.reset_state()
            plain.reset_state()
    assert nodding.session_config_overrides() == plain.session_config_overrides()


# --------------------------------------------------------------------------- export (needs torch)
def _torch_members(torch, rng: np.random.Generator, with_nod: bool) -> dict:
    members: dict[str, list] = {}
    for source in ("listen", "play", "nod") if with_nod else ("listen", "play"):
        members[source] = []
        for arch, norm in (("mlp", "ln"), ("gru", "l2")):
            spec, w = (nod_member if source == "nod" else random_member)(rng, arch, norm=norm)
            cfg = {"arch": spec["arch"], "norm": norm, "hidden": spec["hidden"]}
            members[source].append({"cfg": cfg, "state": {k: torch.from_numpy(np.array(v)) for k, v in w.items()}})
    return members


def test_export_writes_the_nod_head_and_its_threshold(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tofu_duplex.probe import export_torch_probe_to_npz

    torch.save(_torch_members(torch, np.random.default_rng(1), True), tmp_path / "members.pt")
    out = export_torch_probe_to_npz(tmp_path / "members.pt", tmp_path / "bundle", nod_threshold=0.4)
    probe = OptionCProbe(out)
    assert probe.nod_threshold == pytest.approx(0.4)
    assert json.loads((out / "probe_config.json").read_text(encoding="utf-8"))["heads"]["nod"]["classes"] == ["NOD"]
    assert isinstance(probe.step_nod(_frames(2)[0]), float)
    with np.load(out / "probe_weights.npz") as w:
        assert any(k.startswith("nod.0.") for k in w.files) and any(k.startswith("nod.1.") for k in w.files)


def test_export_without_a_nod_head_writes_none(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tofu_duplex.probe import export_torch_probe_to_npz

    torch.save(_torch_members(torch, np.random.default_rng(1), False), tmp_path / "members.pt")
    out = export_torch_probe_to_npz(tmp_path / "members.pt", tmp_path / "bundle")
    probe = OptionCProbe(out)
    assert probe.nod_threshold is None and probe.step_nod(_frames(2)[0]) is None
    assert "nod" not in json.loads((out / "probe_config.json").read_text(encoding="utf-8"))["heads"]


@pytest.mark.parametrize("with_nod, threshold", ((True, None), (False, 0.4)))
def test_export_refuses_a_nod_head_without_a_threshold_and_a_threshold_without_a_head(tmp_path: Path, with_nod: bool, threshold) -> None:
    torch = pytest.importorskip("torch")
    from tofu_duplex.probe import export_torch_probe_to_npz

    torch.save(_torch_members(torch, np.random.default_rng(1), with_nod), tmp_path / "members.pt")
    with pytest.raises(ValueError):
        export_torch_probe_to_npz(tmp_path / "members.pt", tmp_path / "bundle", nod_threshold=threshold)


# --------------------------------------------------------------------------- more bundles that must be refused
def test_a_nod_member_with_more_than_one_output_is_refused(tmp_path: Path) -> None:
    spec, weights = random_member(np.random.default_rng(3), "mlp")  # a listening-style member: three outputs
    with pytest.raises(ValueError):
        OptionCProbe(_bundle(tmp_path, [(spec, weights)]))


def test_a_threshold_without_a_nod_head_is_refused(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    members = [random_member(rng, "mlp")]
    with pytest.raises(ValueError):
        OptionCProbe(write_bundle(tmp_path, members, members, nod_threshold=0.5))
