"""Option C (stock KV + NumPy hidden-state probe): probe math, FSM model check, engine and server."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import Params, StrictKVEngine  # noqa: E402
from option_c_fakes import (  # noqa: E402
    CONTROL_IDS,
    DIM,
    OptionCEngine,
    OptionCHarness,
    SpanOracle,
    embed_frame,
    ensemble_bundle,
    level_pcm,
    random_member,
    readout_bundle,
    write_bundle,
)
from test_server_runtime import _Wire, wire  # noqa: E402, F401
from tofu_duplex import llama_engine  # noqa: E402
from tofu_duplex.probe import LISTENING, PLAYING, OptionCProbe  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    BOA_ID,
    EOA_ID,
    TURN_END,
    HistoryTurn,
    PromptBuilder,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

CONFIRM_GRID = list(product((1, 2, 3), repeat=3))
HEAD_IDS = {LISTENING: (ACT_IDLE, ACT_LISTEN, ACT_SPEAK), PLAYING: (ACT_IDLE, ACT_LISTEN, ACT_YIELD)}


@pytest.fixture(scope="module")
def readout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return readout_bundle(tmp_path_factory.mktemp("readout"))


@pytest.fixture(scope="module")
def ensemble(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return ensemble_bundle(tmp_path_factory.mktemp("ensemble"))


def _session(engine: OptionCEngine, bundle: Path, **cfg: object) -> DuplexSession:
    probe = OptionCProbe(bundle)
    base = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0, **cfg})
    session = DuplexSession(engine, system_text="固定", cfg=base, probe=probe)
    session.start()
    return session


def _assert_native_kv(session: DuplexSession, engine: OptionCEngine) -> None:
    assert engine.violations == []
    assert engine.control_tokens() == []
    assert engine.literal_pad_decodes == 0
    assert session.trace_tokens() == engine.expected_trace()


# ---------------------------------------------------------------------------
# 1. NumPy probe against an independent whole-sequence reference
# ---------------------------------------------------------------------------

_erf = np.vectorize(math.erf)


def _ref_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _ref_layer_norm(x: np.ndarray, weight: np.ndarray | None = None, bias: np.ndarray | None = None) -> np.ndarray:
    out = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    return out if weight is None else out * weight + bias


def _ref_features(ticks: list[np.ndarray], mode: str) -> np.ndarray:
    """`[T, blocks, D]` probe inputs from `T` ticks of frame states."""
    rows, prev = [], None
    for frames in ticks:
        last = frames[-1].astype(np.float64)
        if mode == "last1":
            rows.append(np.stack([last]))
            continue
        blocks = [frames.astype(np.float64).mean(0), last]
        if mode == "pool6_mean_last_delta":
            blocks.append(last - (last if prev is None else prev))
            prev = last
        rows.append(np.stack(blocks))
    return np.stack(rows)


def _ref_logits(spec: dict, w: dict[str, np.ndarray], feats: np.ndarray) -> np.ndarray:
    """One member over a whole sequence, written from the PyTorch layer definitions."""
    w = {k: v.astype(np.float64) for k, v in w.items()}
    norm = spec["norm"]
    x = feats
    if norm == "ln":
        x = _ref_layer_norm(x)
    elif norm == "l2":
        x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12) * math.sqrt(x.shape[-1])
    x = x.reshape(len(x), -1)
    if norm == "zs":
        x = np.clip((x - w["mean"]) / w["std"], -8.0, 8.0)
    h = _ref_gelu(_ref_layer_norm(x @ w["body.0.weight"].T + w["body.0.bias"], w["body.1.weight"], w["body.1.bias"]))
    if spec["arch"] == "mlp":
        mid = _ref_gelu(h @ w["head.0.weight"].T + w["head.0.bias"])
        return mid @ w["head.2.weight"].T + w["head.2.bias"]
    if spec["arch"] == "gru":
        n = spec["hidden"]
        state = np.zeros(n)
        out = []
        for row in h:
            gi = w["gru.weight_ih_l0"] @ row + w["gru.bias_ih_l0"]
            gh = w["gru.weight_hh_l0"] @ state + w["gru.bias_hh_l0"]
            r = 1.0 / (1.0 + np.exp(-(gi[:n] + gh[:n])))
            z = 1.0 / (1.0 + np.exp(-(gi[n : 2 * n] + gh[n : 2 * n])))
            cand = np.tanh(gi[2 * n :] + r * gh[2 * n :])
            state = (1.0 - z) * cand + z * state
            out.append(state)
        return np.stack(out) @ w["head.weight"].T + w["head.bias"]
    for i, dilation in enumerate(spec["dilations"]):
        conv = w[f"convs.{i}.weight"]  # [out, in, 3]
        padded = np.concatenate([np.zeros((2 * dilation, h.shape[1])), h])
        out = np.stack(
            [
                sum(conv[:, :, k] @ padded[t + k * dilation] for k in range(3)) + w[f"convs.{i}.bias"]
                for t in range(len(h))
            ]
        )
        h = _ref_layer_norm(h + _ref_gelu(out), w[f"norms.{i}.weight"], w[f"norms.{i}.bias"])
    return h @ w["head.weight"].T + w["head.bias"]


def _ref_ensemble(members: list, ticks: list[np.ndarray], mode: str) -> np.ndarray:
    feats = _ref_features(ticks, mode)
    total = 0.0
    for spec, w in members:
        lg = _ref_logits(spec, w, feats)
        lg = lg - lg.max(-1, keepdims=True)
        total = total + lg - np.log(np.exp(lg).sum(-1, keepdims=True))
    return total / len(members)


def _random_ticks(rng: np.random.Generator, n: int = 12) -> list[np.ndarray]:
    # Uneven tick lengths: carryover and playback replays start with a short tick.
    return [(2.0 * rng.standard_normal((int(rng.integers(1, 7)), DIM))).astype(np.float32) for _ in range(n)]


def _stream(probe: OptionCProbe, state: str, ticks: list[np.ndarray]) -> np.ndarray:
    scores = [probe.step(state, f) for f in ticks]
    return np.array([[s[t] for t in HEAD_IDS[state]] for s in scores])


BLOCKS = {"last1": 1, "pool6_mean_last": 2, "pool6_mean_last_delta": 3}


@pytest.mark.parametrize("mode", list(BLOCKS))
@pytest.mark.parametrize("norm", ("ln", "l2", "zs", "none"))
@pytest.mark.parametrize("arch", ("mlp", "gru", "tcn"))
def test_streaming_member_equals_the_whole_sequence_forward(tmp_path: Path, arch: str, norm: str, mode: str) -> None:
    rng = np.random.default_rng([BLOCKS[mode], len(arch) + len(norm)])
    members = [random_member(rng, arch, norm=norm, blocks=BLOCKS[mode]) for _ in range(2)]
    probe = OptionCProbe(write_bundle(tmp_path, members, members, feature_mode=mode))
    ticks = _random_ticks(rng)
    for state in (LISTENING, PLAYING):
        np.testing.assert_allclose(_stream(probe, state, ticks), _ref_ensemble(members, ticks, mode), atol=1e-4)


def test_mixed_ensemble_is_the_mean_of_member_log_probabilities(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    members = [
        random_member(rng, "gru", "ln", hidden=6),
        random_member(rng, "mlp", "zs", hidden=5),
        random_member(rng, "tcn", "l2", hidden=4),
        random_member(rng, "gru", "ln", hidden=6),
        random_member(rng, "mlp", "none", hidden=7),
    ]
    probe = OptionCProbe(write_bundle(tmp_path, members, members[::-1]))
    ticks = _random_ticks(rng)
    np.testing.assert_allclose(_stream(probe, LISTENING, ticks), _ref_ensemble(members, ticks, "last1"), atol=1e-4)
    np.testing.assert_allclose(_stream(probe, PLAYING, ticks), _ref_ensemble(members, ticks, "last1"), atol=1e-4)


@pytest.mark.parametrize("mode", list(BLOCKS))
def test_reset_is_complete_and_heads_are_isolated(tmp_path: Path, mode: str) -> None:
    rng = np.random.default_rng(5)
    members = [random_member(rng, a, blocks=BLOCKS[mode]) for a in ("gru", "tcn", "mlp")]
    bundle = write_bundle(tmp_path, members, members, feature_mode=mode)
    first, second = _random_ticks(rng), _random_ticks(rng)
    fresh = _stream(OptionCProbe(bundle), LISTENING, second)

    probe = OptionCProbe(bundle)
    _stream(probe, LISTENING, first)
    probe.reset_state()
    assert np.array_equal(_stream(probe, LISTENING, second), fresh)

    # Ticks of the other head, and resetting it, leave the listening state where it was.
    probe.reset_state()
    head_part = _stream(probe, LISTENING, second[:5])
    _stream(probe, PLAYING, first)
    probe.reset_state(PLAYING)
    tail_part = _stream(probe, LISTENING, second[5:])
    assert np.array_equal(np.concatenate([head_part, tail_part]), fresh)


def test_delta_block_is_zero_on_the_first_tick_after_a_reset(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    members = [random_member(rng, "mlp", "none", blocks=3)]
    probe = OptionCProbe(write_bundle(tmp_path, members, members, feature_mode="pool6_mean_last_delta"))
    a, b = _random_ticks(rng, 2)
    alone = probe.step(LISTENING, b)
    probe.reset_state()
    probe.step(LISTENING, a)
    assert probe.step(LISTENING, b) != alone
    probe.reset_state(LISTENING)
    assert probe.step(LISTENING, b) == alone


def test_step_rejects_wrong_frame_shapes(readout: Path) -> None:
    probe = OptionCProbe(readout)
    for bad in (np.zeros((0, DIM)), np.zeros(DIM), np.zeros((6, DIM + 1)), np.zeros((1, 6, DIM))):
        with pytest.raises(ValueError, match="emb_frames"):
            probe.step(LISTENING, bad.astype(np.float32))


def _rewrite_config(bundle: Path, edit) -> None:
    path = bundle / "probe_config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    edit(cfg)
    path.write_text(json.dumps(cfg), encoding="utf-8")


def _rewrite_weights(bundle: Path, edit) -> None:
    with np.load(bundle / "probe_weights.npz") as data:
        arrays = {k: data[k] for k in data.files}
    edit(arrays)
    np.savez(bundle / "probe_weights.npz", **arrays)


@pytest.mark.parametrize(
    "edit,error",
    [
        (lambda c: c.update(version=2), ValueError),
        (lambda c: c.update(feature_mode="pool9"), ValueError),
        (lambda c: c.update(feature_mode="pool6_mean_last"), ValueError),  # weights are last1
        (lambda c: c.update(embedding_dim=DIM + 1), ValueError),
        (lambda c: c["heads"]["listening"].update(classes=["ACT_IDLE", "ACT_SPEAK", "ACT_LISTEN"]), ValueError),
        (lambda c: c["heads"]["playing"]["members"][0].update(arch="lstm"), ValueError),
        (lambda c: c["heads"]["playing"]["members"][0].update(norm="batch"), ValueError),
        (lambda c: c["heads"]["playing"].update(members=[]), ValueError),
        (lambda c: c.update(listening_bias={"ACT_BACKCHANNEL": 1.0}), ValueError),
        (lambda c: c["heads"].pop("playing"), KeyError),
    ],
)
def test_bad_config_is_rejected_at_load(tmp_path: Path, edit, error) -> None:
    bundle = readout_bundle(tmp_path)
    _rewrite_config(bundle, edit)
    with pytest.raises(error):
        OptionCProbe(bundle)


def test_missing_and_truncated_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OptionCProbe(tmp_path / "nowhere")
    bundle = readout_bundle(tmp_path / "a")
    weights = bundle / "probe_weights.npz"
    weights.write_bytes(weights.read_bytes()[:200])
    with pytest.raises(Exception):
        OptionCProbe(bundle)
    weights.unlink()
    with pytest.raises(FileNotFoundError):
        OptionCProbe(bundle)
    missing = readout_bundle(tmp_path / "b")
    _rewrite_weights(missing, lambda a: a.pop("playing.0.body.1.bias"))
    with pytest.raises(KeyError):
        OptionCProbe(missing)


def _poison(arrays: dict) -> None:
    arrays["listening.0.head.2.weight"] = np.full_like(arrays["listening.0.head.2.weight"], np.nan)


def _four_classes(arrays: dict) -> None:
    arrays["listening.0.head.2.weight"] = np.eye(4, DIM, dtype=np.float32)
    arrays["listening.0.head.2.bias"] = np.zeros(4, dtype=np.float32)


@pytest.mark.parametrize(
    "config_edit,weights_edit",
    [
        pytest.param(None, _poison, id="nan-weights"),
        pytest.param(None, _four_classes, id="four-output-head"),
        pytest.param(lambda c: c.update(logit_ema_alpha_listening=0.0), None, id="ema-alpha-zero"),
        pytest.param(lambda c: c.update(logit_ema_alpha_playing=5.0), None, id="ema-alpha-above-one"),
    ],
)
def test_corrupt_bundle_contents_are_rejected_at_load(tmp_path: Path, config_edit, weights_edit) -> None:
    bundle = readout_bundle(tmp_path)
    if config_edit:
        _rewrite_config(bundle, config_edit)
    if weights_edit:
        _rewrite_weights(bundle, weights_edit)
    with pytest.raises(ValueError):
        OptionCProbe(bundle)


def test_tcn_member_without_dilations_is_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    members = [random_member(rng, "tcn")]
    bundle = write_bundle(tmp_path, members, members)
    _rewrite_config(bundle, lambda c: c["heads"]["listening"]["members"][0].pop("dilations"))
    with pytest.raises(ValueError):
        OptionCProbe(bundle)


def test_non_finite_hidden_states_never_start_a_reply(readout: Path) -> None:
    engine = OptionCEngine()
    session = _session(engine, readout)
    engine.nonfinite = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = session.step_audio(level_pcm(ACT_IDLE))
    assert result is not None and result.decision != ACT_SPEAK


def test_non_finite_scores_after_speech_keep_listening_and_do_not_linger(readout: Path) -> None:
    engine = OptionCEngine()
    session = _session(
        engine, readout, speech_onset_confirm_ticks=1, speak_confirm_ticks=1, logit_ema_alpha_listening=0.5
    )
    session.step_audio(level_pcm(ACT_LISTEN))
    engine.nonfinite = True
    for i in range(40):
        r = session.step_audio(level_pcm(ACT_IDLE, i))
        assert r is not None
        assert (r.decision, r.dropped_idle, r.logits_summary) == (ACT_LISTEN, False, {})
    engine.nonfinite = False
    r = session.step_audio(level_pcm(ACT_SPEAK))
    assert r is not None and r.decision == ACT_SPEAK


def test_non_finite_scores_during_playback_do_not_yield(readout: Path) -> None:
    engine = OptionCEngine()
    session = _session(engine, readout, yield_confirm_ticks=1, logit_ema_alpha_playing=0.5)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    engine.nonfinite = True
    r = session.step_audio(level_pcm(ACT_YIELD))
    assert r is not None and (r.decision, r.logits_summary) == (ACT_IDLE, {})
    engine.nonfinite = False
    r = session.step_audio(level_pcm(ACT_YIELD, 1))
    assert r is not None and r.decision == ACT_YIELD


def test_exported_torch_probe_matches_numpy(tmp_path: Path) -> None:
    """Runs only where torch is installed; the runtime venv has none."""
    torch = pytest.importorskip("torch")
    from tofu_duplex.probe import export_torch_probe_to_npz, max_logit_diff

    rng = np.random.default_rng(9)
    members = {}
    for source in ("listen", "play"):
        members[source] = []
        for arch, norm in (("mlp", "ln"), ("gru", "l2"), ("tcn", "zs")):
            spec, w = random_member(rng, arch, norm=norm)
            cfg = {"arch": spec["arch"], "norm": norm, "hidden": spec["hidden"]}
            members[source].append({"cfg": cfg, "state": {k: torch.from_numpy(np.array(v)) for k, v in w.items()}})
    torch.save(members, tmp_path / "members.pt")
    out = export_torch_probe_to_npz(tmp_path / "members.pt", tmp_path / "bundle")
    assert max(max_logit_diff(tmp_path / "members.pt", out).values()) < 1e-4


# ---------------------------------------------------------------------------
# 2. FSM model check in Option C
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("onset,speak,yield_", CONFIRM_GRID)
def test_model_check_all_reachable_states(readout: Path, onset: int, speak: int, yield_: int) -> None:
    """Breadth-first over every reachable FSM state; every step also checks KV and probe state."""
    params = Params(onset=onset, speak=speak, yield_=yield_, frames_per_tick=2, max_span=3)

    def replay(path: tuple[str, ...]) -> OptionCHarness:
        h = OptionCHarness(params, bundle=readout)
        for action in path:
            h.apply(action, check=False)
        return h

    start = replay(())
    start.check()
    seen = {start.ref}
    queue: deque[tuple[str, ...]] = deque([()])
    edges: set[tuple[str, str]] = set()
    while queue:
        path = queue.popleft()
        for action in replay(path).actions():
            h = replay(path)
            edges.add((h.ref.mode, action))
            h.apply(action)
            if h.ref not in seen:
                seen.add(h.ref)
                queue.append(path + (action,))
    assert {m for m, _ in edges} == {"listen", "spoken", "play", "yielded"}
    assert {a for _, a in edges} == {
        "L", "I", "S", "Y", "reply", "asr", "text",
        "stop", "stop_trunc", "stop_yield", "stop_yield_trunc", "dup_stop", "dup_stop_yield",
    }  # fmt: skip


@pytest.mark.parametrize("seed", range(8))
def test_randomized_walk_with_recurrent_probe_and_ema(tmp_path: Path, seed: int) -> None:
    """GRU + TCN members and EMA make any state carried across a span visible in the scores."""
    rng = np.random.default_rng(seed)
    bundle = ensemble_bundle(tmp_path, seed=seed)
    params = Params(
        onset=1 + seed % 3,
        speak=1 + seed % 2,
        yield_=1 + seed % 3,
        max_span=4 + seed % 2,
        frames_per_tick=2 + seed % 2,
        lookback=3 + seed % 3,
    )
    h = OptionCHarness(params, bundle=bundle)
    taken: set[str] = set()
    for _ in range(600):
        choices = h.actions()
        action = choices[int(rng.integers(len(choices)))]
        taken.add(action)
        h.apply(action)
    assert len(h.turns) >= 5
    assert {"L", "I", "S", "Y", "reply", "stop", "stop_trunc", "asr", "text"} <= taken


@pytest.mark.parametrize("onset", (1, 2, 3))
@pytest.mark.parametrize("idles", (1, 3, 10, 40))
def test_p0_4_latched_speech_is_never_dropped_and_no_idle_run_answers(readout: Path, onset: int, idles: int) -> None:
    h = OptionCHarness(Params(onset=onset, max_span=500), bundle=readout)
    for _ in range(onset):
        h.apply("L")
    heard = list(h.span)
    for _ in range(3):
        for _ in range(idles):
            h.apply("I")
        h.apply("L")
    assert h.ref.mode == "listen"
    assert h.span[: len(heard)] == heard


@pytest.mark.parametrize("idles", (0, 1, 3))
@pytest.mark.parametrize("blip", ("L", "Y"))
def test_s7_single_playback_blip_never_forces_a_reply(readout: Path, blip: str, idles: int) -> None:
    h = OptionCHarness(Params(onset=2, yield_=2, max_span=500), bundle=readout)
    h.apply("S")
    h.apply("reply")
    h.apply(blip)
    for _ in range(idles):
        h.apply("I")
    h.apply("stop")
    for _ in range(4):
        h.apply("I")
        assert h.ref.mode == "listen"


def test_s7_speech_straddling_the_end_of_playback_is_confirmed(readout: Path) -> None:
    h = OptionCHarness(Params(onset=2, max_span=500), bundle=readout)
    h.apply("S")
    h.apply("reply")
    h.apply("L")
    h.apply("stop")
    h.apply("L")
    assert h.ref.latched is True
    for _ in range(12):
        h.apply("I")
    assert h.ref.mode == "listen"  # it was heard as speech, and only SPEAK ends it


def test_multi_turn_audio_history_survives_every_resync(readout: Path) -> None:
    h = OptionCHarness(Params(max_span=4, frames_per_tick=3), bundle=readout)
    spoken: list[list[bytes]] = []
    for turn in range(5):
        for _ in range(turn % 3 + 1):
            h.apply("L")
        h.apply("S")
        spoken.append(list(h.span))
        h.apply("reply")
        h.apply("text")
        h.apply("stop_trunc" if turn % 2 else "stop")
    assert [b for b in h.engine.audio_blocks() if b] == spoken
    assert h.engine.control_tokens() == []


def test_idle_drops_do_not_grow_the_kv_or_carry_probe_state(ensemble: Path) -> None:
    engine = OptionCEngine()
    session = _session(engine, ensemble)
    oracle = SpanOracle(ensemble, 6, 0.6, 0.6)
    sizes, lead_in = set(), []
    for i in range(30):
        first = len(engine.push_log)
        result = session.step_audio(level_pcm(ACT_IDLE, i % 3))
        assert result is not None and result.dropped_idle
        new = engine.push_log[first : first + 6]
        oracle.open(LISTENING)
        if lead_in:
            oracle.hear([engine.emb_by_sig[s] for s in lead_in])
        scores = oracle.hear([engine.emb_by_sig[s] for s in new])
        for tid, value in result.logits_summary.items():
            assert value == pytest.approx(scores[tid], abs=1e-3), f"tick {i}"
        lead_in = (lead_in + new)[-session.cfg.idle_lookback_frames :]
        sizes.add(engine.cur_pos)
    assert max(sizes) == min(sizes) + 6  # 6 kept frames after the first tick, then 12
    _assert_native_kv(session, engine)


def test_start_forgets_the_previous_stream(ensemble: Path) -> None:
    engine = OptionCEngine()
    session = _session(engine, ensemble)
    for _ in range(5):
        session.step_audio(level_pcm(ACT_LISTEN, 9))
    session.start()
    first = len(engine.push_log)
    again = []
    for i in range(4):
        result = session.step_audio(level_pcm(ACT_LISTEN, i))
        assert result is not None
        again.append(result.logits_summary)
    oracle = SpanOracle(ensemble, 6, 0.6, 0.6)
    frames = [engine.emb_by_sig[s] for s in engine.push_log[first:]]
    assert len(frames) == 24
    for i, summary in enumerate(again):
        scores = oracle.hear(frames[6 * i : 6 * i + 6])
        for tid, value in summary.items():
            assert value == pytest.approx(scores[tid], abs=1e-3), f"tick {i}"


# ---------------------------------------------------------------------------
# 3. Per-state bias and causal EMA, with and without a probe
# ---------------------------------------------------------------------------


def test_bias_applies_to_its_own_state_only(readout: Path) -> None:
    engine = OptionCEngine()
    session = _session(
        engine,
        readout,
        listening_bias={ACT_SPEAK: 100.0},
        playing_bias={ACT_IDLE: 100.0},
    )
    heard = session.step_audio(level_pcm(ACT_IDLE))
    assert heard is not None and (heard.raw_decision, heard.decision) == (ACT_SPEAK, ACT_SPEAK)
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    playing = session.step_audio(level_pcm(ACT_YIELD))
    assert playing is not None and playing.raw_decision == ACT_IDLE
    # The reported scores are the probe's, not the biased ones.
    assert playing.logits_summary[ACT_YIELD] > playing.logits_summary[ACT_IDLE]


def test_option_c_ema_is_causal_and_restarts_with_the_span(tmp_path: Path) -> None:
    bundle = readout_bundle(tmp_path, logit_ema_alpha_listening=0.25, logit_ema_alpha_playing=1.0)
    engine = OptionCEngine()
    session = _session(engine, bundle)
    first = session.step_audio(level_pcm(ACT_LISTEN))
    assert first is not None and first.raw_decision == ACT_LISTEN
    # One SPEAK tick is outweighed by the history at alpha 0.25; the third one is not.
    ticks = [session.step_audio(level_pcm(ACT_SPEAK, i)) for i in range(3)]
    assert [t.raw_decision for t in ticks if t is not None] == [ACT_LISTEN, ACT_LISTEN, ACT_SPEAK]
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    session.transition_playing_to_listening(spoken_prefix="よ", triggered_by_yield=False)
    restarted = session.step_audio(level_pcm(ACT_SPEAK))
    assert restarted is not None and restarted.raw_decision == ACT_SPEAK


class _ScriptedLogitsEngine(StrictKVEngine):
    """Control-token fake whose probe tail returns exactly the scripted decision logits."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: deque[dict[int, float]] = deque()

    def close_audio_span(self, tail_ids=(), compute_last_logits: bool = True) -> int:
        self.decisions.append(ACT_IDLE)
        n = super().close_audio_span(tail_ids, compute_last_logits=compute_last_logits)
        logits = np.full(self.vocab_size, -50.0, dtype=np.float32)
        for tid, value in self.scripts.popleft().items():
            logits[tid] = value
        self._logits = logits
        return n


def _logits(idle: float = 0.0, listen: float = 0.0, third: float = 0.0) -> dict[int, float]:
    return {ACT_IDLE: idle, ACT_LISTEN: listen, ACT_SPEAK: third, ACT_YIELD: third}


def test_control_token_mode_uses_the_same_bias_and_ema_rules() -> None:
    engine = _ScriptedLogitsEngine()
    cfg = SessionConfig(
        decision_bias={ACT_IDLE: -100.0},
        listening_bias={ACT_SPEAK: 1.0},
        logit_ema_alpha_listening=0.5,
    )
    session = DuplexSession(engine, cfg=cfg)
    session.start()
    engine.scripts.extend([_logits(listen=4.0), _logits(third=4.0)])
    a = session.step_audio(level_pcm(ACT_LISTEN))
    b = session.step_audio(level_pcm(ACT_LISTEN))
    assert a is not None and b is not None
    assert (a.raw_decision, a.logits_summary[ACT_LISTEN]) == (ACT_LISTEN, 4.0)
    # EMA after tick 2: listen 2, speak 2; the listening bias (+1) decides for speak.
    assert (b.logits_summary[ACT_LISTEN], b.logits_summary[ACT_SPEAK]) == (2.0, 2.0)
    assert b.raw_decision == ACT_SPEAK
    # Playback has no override, so it falls back to `decision_bias` and applies no EMA (alpha 1).
    session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
    engine.scripts.extend([_logits(idle=9.0, listen=1.0, third=0.5), _logits(third=3.0)])
    p = session.step_audio(level_pcm(ACT_LISTEN))
    q = session.step_audio(level_pcm(ACT_LISTEN))
    assert p is not None and q is not None
    assert (p.raw_decision, q.raw_decision) == (ACT_LISTEN, ACT_YIELD)
    assert q.logits_summary[ACT_LISTEN] == 0.0


def test_control_token_mode_ignores_non_finite_logits_and_recovers() -> None:
    engine = _ScriptedLogitsEngine()
    session = DuplexSession(engine, cfg=SessionConfig(logit_ema_alpha_listening=0.5))
    session.start()
    engine.scripts.extend([_logits(third=float("nan")), _logits(third=4.0)])
    bad = session.step_audio(level_pcm(ACT_SPEAK))
    good = session.step_audio(level_pcm(ACT_SPEAK, 1))
    assert bad is not None and good is not None
    assert (bad.decision, bad.dropped_idle) == (ACT_IDLE, True)
    assert good.decision == ACT_SPEAK


def test_control_token_defaults_leave_logits_untouched() -> None:
    cfg = SessionConfig()
    assert (cfg.listening_bias, cfg.playing_bias) == (None, None)
    assert (cfg.logit_ema_alpha_listening, cfg.logit_ema_alpha_playing) == (1.0, 1.0)


# ---------------------------------------------------------------------------
# 4. P0-3 in-generation probe
# ---------------------------------------------------------------------------

REPLY = "こんにちは。元気ですか。"


def _sealed(bundle: Path, **cfg: object) -> tuple[DuplexSession, OptionCEngine]:
    engine = OptionCEngine()
    session = _session(engine, bundle, **cfg)
    result = session.step_audio(level_pcm(ACT_SPEAK))
    assert result is not None and result.decision == ACT_SPEAK
    return session, engine


def _once(pcm: np.ndarray):
    pending = [pcm]
    return lambda: pending.pop() if pending else None


@pytest.mark.parametrize("verdict", (ACT_LISTEN, ACT_IDLE))
def test_in_generation_probe_leaves_the_kv_and_the_probe_as_they_were(ensemble: Path, verdict: int) -> None:
    session, engine = _sealed(ensemble)
    engine.say(REPLY)
    plain = list(engine.generation)
    snapshots: list[tuple[list, int]] = []

    def state() -> tuple[list, int]:
        return list(engine.slots), engine.cur_pos

    pending = [level_pcm(verdict, 3)]

    def pop() -> np.ndarray | None:
        if not pending:
            return None
        snapshots.append(state())
        return pending.pop()

    original_rollback = engine.rollback

    def rollback(pos: int) -> None:
        original_rollback(pos)
        if snapshots and len(snapshots) == 1:
            snapshots.append(state())

    engine.rollback = rollback  # type: ignore[method-assign]
    result = session.generate_reply(pop_incoming_pcm=pop)
    assert (result.interrupted, result.text) == (False, REPLY)
    assert len(snapshots) == 2 and snapshots[0] == snapshots[1]
    assert result.token_ids == [t for t in plain if t != TURN_END]
    _assert_native_kv(session, engine)

    # The playback span opens on a clean probe and hears the audio that arrived during generation.
    first = len(engine.push_log)
    session.enter_playing(user_turn_text=None, user_audio_n_tokens=6, ai_text=result.text)
    tick = session.step_audio(level_pcm(ACT_LISTEN, 5))
    assert tick is not None
    oracle = SpanOracle(ensemble, 6, 0.6, 0.6)
    oracle.open(PLAYING)
    sigs = engine.push_log[first:]
    oracle.hear([engine.emb_by_sig[s] for s in sigs[-12:-6]])
    scores = oracle.hear([engine.emb_by_sig[s] for s in sigs[-6:]])
    for tid, value in tick.logits_summary.items():
        assert value == pytest.approx(scores[tid], abs=1e-3)
    _assert_native_kv(session, engine)


@pytest.mark.parametrize("confirm", (1, 2, 3))
def test_in_generation_yield_needs_consecutive_probes(readout: Path, confirm: int) -> None:
    session, engine = _sealed(readout, yield_confirm_ticks=confirm)
    engine.say("".join(chr(0x3042 + i) for i in range(48)))  # no repeats: the loop guard must not fire
    pending = [level_pcm(ACT_YIELD, i) for i in range(confirm)]
    calls = []

    def pop() -> np.ndarray | None:
        if not pending:
            return None
        calls.append(len(calls))
        return pending.pop()

    result = session.generate_reply(pop_incoming_pcm=pop)
    assert (result.interrupted, result.stopped_reason, len(calls)) == (True, "yield", confirm)
    assert result.carryover_pcm is not None
    assert result.carryover_pcm.size == confirm * 6 * AUDIO_FRAME_SAMPLES
    _assert_native_kv(session, engine)
    carried = session.transition_playing_to_listening(
        spoken_prefix="", triggered_by_yield=True, interrupted_user_audio_n_tokens=6
    )
    assert carried == confirm * 6
    assert [len(b) for b in engine.audio_blocks()] == [6, confirm * 6]
    follow = session.step_audio(level_pcm(ACT_IDLE))
    assert follow is not None and follow.decision != ACT_IDLE and not follow.dropped_idle
    _assert_native_kv(session, engine)


def test_in_generation_probe_with_non_finite_scores_does_not_interrupt(readout: Path) -> None:
    session, engine = _sealed(readout, yield_confirm_ticks=1)
    engine.say(REPLY)
    engine.nonfinite = True
    result = session.generate_reply(pop_incoming_pcm=_once(level_pcm(ACT_YIELD)))
    assert (result.interrupted, result.text) == (False, REPLY)
    _assert_native_kv(session, engine)


def test_text_turn_leaves_the_probe_where_it_was(ensemble: Path) -> None:
    def run(interrupt: bool) -> list[dict[int, float]]:
        engine = OptionCEngine()
        session = _session(engine, ensemble, speech_onset_confirm_ticks=1)
        out = []
        for i in range(6):
            if interrupt and i in (2, 4):
                session.generate_text_turn("コメント")
            result = session.step_audio(level_pcm(ACT_LISTEN, i))
            assert result is not None
            out.append(result.logits_summary)
        _assert_native_kv(session, engine)
        return out

    for plain, interrupted in zip(run(False), run(True)):
        assert interrupted == pytest.approx(plain, abs=1e-3)


def test_text_turn_between_speak_and_reply_keeps_the_native_kv(readout: Path) -> None:
    session, engine = _sealed(readout)
    before = list(engine.slots)
    engine.say("うん。")
    assert session.generate_text_turn("コメント").text == "うん。"
    assert engine.slots == before
    engine.say("はい。")
    assert session.generate_reply().text == "はい。"
    _assert_native_kv(session, engine)


def test_session_refuses_an_engine_that_cannot_feed_the_probe(readout: Path, tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        DuplexSession(StrictKVEngine(), probe=OptionCProbe(readout))
    engine = OptionCEngine()
    engine.n_embd_out = DIM + 1
    with pytest.raises(ValueError, match="embedding_dim"):
        DuplexSession(engine, probe=OptionCProbe(readout))


def test_bundle_calibration_becomes_the_session_config(tmp_path: Path) -> None:
    bundle = readout_bundle(
        tmp_path,
        listening_bias={"ACT_IDLE": 2.0},
        playing_bias={"ACT_YIELD": -0.25},
        logit_ema_alpha_listening=0.7,
        logit_ema_alpha_playing=0.5,
        hysteresis={"onset_confirm_ticks": 2, "speak_confirm_ticks": 3, "yield_confirm_ticks": 2},
    )
    cfg = DuplexSession(OptionCEngine(), probe=OptionCProbe(bundle)).cfg
    assert (cfg.listening_bias, cfg.playing_bias) == ({ACT_IDLE: 2.0}, {ACT_YIELD: -0.25})
    assert (cfg.logit_ema_alpha_listening, cfg.logit_ema_alpha_playing) == (0.7, 0.5)
    assert (cfg.speech_onset_confirm_ticks, cfg.speak_confirm_ticks, cfg.yield_confirm_ticks) == (2, 3, 2)


# ---------------------------------------------------------------------------
# 5. The real `Gemma4AudioEngine` over a fake llama.dll: embedding toggling and KV positions
# ---------------------------------------------------------------------------

VOCAB = 2048


class _FakeLlama:
    """Just enough of the C API, checking what llama.cpp would reject or silently get wrong."""

    def __init__(self) -> None:
        self.kv: list[object] = []
        self.embeddings = False
        self.logits: np.ndarray | None = None
        self.rows: list[np.ndarray | None] = []
        self.reply: deque[int] = deque()
        self.due = False  # logits are resolved when read, so a reply can be scripted after sealing
        self.errors: list[str] = []

    def llama_decode(self, _ctx, batch) -> int:
        n = batch.n_tokens
        if [batch.pos[i] for i in range(n)] != list(range(len(self.kv), len(self.kv) + n)):
            self.errors.append("non-contiguous positions")
        flags = [batch.logits[i] for i in range(n)]
        self.logits, self.rows, self.due = None, [], False
        if batch.token:
            self.kv.extend(int(batch.token[i]) for i in range(n))
            if any(flags):
                if self.embeddings:
                    self.errors.append("reply logits requested with embeddings still enabled")
                self.due = True
        else:
            rows = np.ctypeslib.as_array(batch.embd, shape=(n, DIM)).copy()
            self.kv.extend(AUDIO_PAD_ID for _ in range(n))
            self.rows = [rows[i] if flags[i] and self.embeddings else None for i in range(n)]
        return 0

    def llama_get_logits_ith(self, _ctx, _i):
        ptr = llama_engine.POINTER(llama_engine.c_float)
        if self.due:
            self.logits = np.full(VOCAB, -50.0, dtype=np.float32)
            self.logits[self.reply.popleft() if self.reply else TURN_END] = 50.0
            self.due = False
        if self.logits is None:
            return ptr()
        return self.logits.ctypes.data_as(ptr)

    def llama_get_embeddings_ith(self, _ctx, i):
        ptr = llama_engine.POINTER(llama_engine.c_float)
        if i >= len(self.rows) or self.rows[i] is None:
            return ptr()
        return self.rows[i].ctypes.data_as(ptr)

    def llama_set_embeddings(self, _ctx, enabled: bool) -> None:
        self.embeddings = bool(enabled)

    def llama_memory_seq_rm(self, _mem, _seq, p0: int, _p1: int) -> bool:
        del self.kv[p0:]
        self.logits, self.rows, self.due = None, [], False
        return True

    def llama_memory_clear(self, _mem, _data: bool) -> None:
        self.kv.clear()
        self.logits, self.rows, self.due = None, [], False

    def llama_vocab_is_eog(self, _vocab, token: int) -> bool:
        return token == TURN_END


def _fake_bindings(llama: _FakeLlama) -> SimpleNamespace:
    """What `Gemma4AudioEngine.__init__` asks of the three DLLs besides decoding."""
    for name, value in {
        "llama_backend_init": None,
        "llama_model_load_from_file": 1,
        "llama_init_from_model": 1,
        "llama_get_memory": 1,
        "llama_model_get_vocab": 1,
        "llama_vocab_n_tokens": VOCAB,
        "llama_model_n_embd": DIM,
        "llama_model_n_embd_inp": DIM,
        "llama_model_n_embd_out": DIM,
    }.items():
        setattr(llama, name, lambda *_a, _value=value: _value)
    llama.llama_model_default_params = llama.llama_context_default_params = SimpleNamespace
    mtmd = SimpleNamespace(
        mtmd_context_params_default=SimpleNamespace,
        mtmd_init_from_file=lambda *_a: 1,
        mtmd_support_audio=lambda _ctx: True,
        mtmd_get_audio_sample_rate=lambda _ctx: 16000,
        mtmd_default_marker=lambda: None,
    )
    return SimpleNamespace(llama=llama, mtmd=mtmd, ggml=SimpleNamespace(), dll_dir="")


def _real_engine(
    monkeypatch: pytest.MonkeyPatch, max_span: int = 500
) -> tuple[llama_engine.Gemma4AudioEngine, _FakeLlama]:
    lib = _FakeLlama()
    monkeypatch.setattr(llama_engine, "LlamaBindings", lambda *_a, **_kw: _fake_bindings(lib))
    engine = llama_engine.Gemma4AudioEngine(
        llama_engine.EngineConfig(
            model_path="m",
            mmproj_path="p",
            quiet=False,
            verify_control_tokens=False,
            require_patched_tokens=False,
            max_audio_span_tokens=max_span,
        )
    )
    words = StrictKVEngine()
    engine.tokenize = words.tokenize
    engine.token_to_piece = words.token_to_piece
    engine.encode_audio_pcm = lambda pcm: np.stack(
        [embed_frame(f) for f in np.asarray(pcm, dtype=np.float32).reshape(-1, AUDIO_FRAME_SAMPLES)]
    )
    return engine, lib


def _assert_real_kv(session: DuplexSession, engine, lib: _FakeLlama) -> None:
    assert lib.errors == []
    assert engine.cur_pos == len(lib.kv)
    assert session.trace_tokens() == lib.kv
    assert CONTROL_IDS.isdisjoint(t for t in lib.kv if t != AUDIO_PAD_ID)


@pytest.mark.parametrize("max_span", (500, 7))
def test_real_engine_toggles_embeddings_around_every_reply(
    ensemble: Path, monkeypatch: pytest.MonkeyPatch, max_span: int
) -> None:
    engine, lib = _real_engine(monkeypatch, max_span)
    probe = OptionCProbe(ensemble)
    cfg = SessionConfig(**probe.session_config_overrides(), temperature=0.0)
    session = DuplexSession(engine, system_text="固定", cfg=cfg, probe=probe)
    session.start()

    def words(text: str) -> list[int]:
        return [engine.tokenize(c)[0] for c in text]

    for turn in range(3):
        for i in range(3):
            session.step_audio(level_pcm(ACT_LISTEN, i), force_decision=ACT_LISTEN)
            assert lib.embeddings, "frame decodes keep hidden-state output on between ticks"
            _assert_real_kv(session, engine, lib)
        assert session.step_audio(level_pcm(ACT_SPEAK), force_decision=ACT_SPEAK) is not None
        assert not lib.embeddings
        _assert_real_kv(session, engine, lib)

        # A comment turn between the decision and the reply replays and reseals the live span.
        lib.reply.extend([*words("ん"), TURN_END])
        assert session.generate_text_turn("コメ").text == "ん"
        _assert_real_kv(session, engine, lib)

        # P0-3 turns embeddings on mid-generation; the next sampled token must not see them.
        lib.reply.extend([*words(REPLY), TURN_END])
        reply = session.generate_reply(pop_incoming_pcm=_once(level_pcm(ACT_LISTEN, turn)))
        assert (reply.interrupted, reply.text) == (False, REPLY)
        _assert_real_kv(session, engine, lib)

        session.enter_playing(user_turn_text=None, user_audio_n_tokens=24, ai_text=reply.text)
        session.step_audio(level_pcm(ACT_IDLE, turn), force_decision=ACT_IDLE)
        _assert_real_kv(session, engine, lib)
        session.transition_playing_to_listening(spoken_prefix=reply.text[:3], triggered_by_yield=False)
        _assert_real_kv(session, engine, lib)

    session.step_audio(level_pcm(ACT_IDLE), force_decision=ACT_IDLE)
    assert lib.kv.count(AUDIO_PAD_ID) >= 3 * 24  # every spoken turn is still there as audio positions
    if max_span == 7:
        assert any(a == EOA_ID and b == BOA_ID for a, b in zip(lib.kv, lib.kv[1:]))
    _assert_real_kv(session, engine, lib)


def test_real_engine_refuses_more_hidden_states_than_it_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _lib = _real_engine(monkeypatch)
    engine.open_audio_span([BOA_ID])
    engine.push_audio_pcm(level_pcm(ACT_LISTEN), compute_embeddings=True)
    assert engine.get_last_n_embeddings(6).shape == (6, DIM)
    assert engine.get_last_n_embeddings(0).shape == (0, DIM)
    with pytest.raises(RuntimeError):
        engine.get_last_n_embeddings(7)
    engine.push_audio_pcm(level_pcm(ACT_LISTEN))
    with pytest.raises(RuntimeError):
        engine.get_last_n_embeddings(1)


def test_native_prompt_layout_has_no_control_tokens() -> None:
    engine = StrictKVEngine()
    pb = PromptBuilder(engine.tokenize, native=True)
    history = [HistoryTurn(user_text=None, user_audio_n_tokens=3, ai_text="は", ai_action_id=ACT_SPEAK)]
    ids = pb.build_prefix_ids("固定", history)
    ids += pb.build_audio_turn_open_ids(10) + pb.build_in_gen_playing_probe_open_ids()
    ids += pb.build_probe_tail_ids() + pb.build_text_turn_open_ids("や")
    assert CONTROL_IDS.isdisjoint(ids)


# ---------------------------------------------------------------------------
# 6. Server with `--probe-dir`
# ---------------------------------------------------------------------------


def _client_modules():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from tofu_duplex import server

    return TestClient, server


def _step_bytes(act: int, counter: int = 0) -> bytes:
    return (level_pcm(act, counter) * 32767.0).astype("<i2").tobytes()


def _until(ws, kind: str, seen: list[dict] | None = None) -> dict:
    for _ in range(100):
        msg = ws.receive_json()
        if seen is not None:
            seen.append(msg)
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"never received {kind}")


def _option_c_app(bundle: Path, asr_fn=None, replace_history_with_asr: bool = False):
    TestClient, server = _client_modules()
    engine = OptionCEngine()
    probe = OptionCProbe(bundle)
    args = server.parse_args(["--model", "m", "--mmproj", "p", "--probe-dir", str(bundle)])
    cfg = replace(server.build_session_config(args, probe), temperature=0.0)
    app = server.create_app(
        engine, asr_fn=asr_fn, session_cfg=cfg, probe=probe, replace_history_with_asr=replace_history_with_asr
    )
    return app, TestClient(app), engine


def test_server_option_c_conversation_and_judge(readout: Path) -> None:
    app, client, engine = _option_c_app(readout, asr_fn=lambda _pcm: "もじおこし", replace_history_with_asr=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        assert client.get("/health").json()["mode"] == "option_c"
        ws.send_json({"type": "session.start", "system_text": "固定"})
        _until(ws, "session.ready")
        engine.say("こんにちは。")
        ws.send_bytes(_step_bytes(ACT_SPEAK))
        seen: list[dict] = []
        _until(ws, "reply.done", seen)
        decision = next(m for m in seen if m["type"] == "decision")
        assert decision["name"] == "ACT_SPEAK" and set(decision["logits"]) == {"9", "12", "14"}
        assert [m["text"] for m in seen if m["type"] == "clause"] == ["こんにちは。"]
        if not any(m["type"] == "transcript.ready" for m in seen):
            _until(ws, "transcript.ready", seen)

        ws.send_bytes(_step_bytes(ACT_YIELD, 1))
        _until(ws, "yield", seen)
        ws.send_json({"type": "playback.stopped", "spokenPrefix": "こん", "triggeredByYield": True})
        assert _until(ws, "listening.resumed")["carryover_tokens"] == 6

        engine.say("[skip]")
        judged = client.post("/v1/judge", json={"user_text": "コメント<unused6>"}).json()
        assert (judged["skipped"], judged["text"]) == (True, "[skip]")
        ws.send_bytes(_step_bytes(ACT_LISTEN, 2))
        _until(ws, "decision")
        session = app.state.runtime.session
        assert [t.user_text for t in session.history] == ["もじおこし"]
        assert len(engine.audio_blocks()[-1]) == 12
        _assert_native_kv(session, engine)


def test_server_option_c_barge_in_during_generation(readout: Path, wire: _Wire) -> None:
    app, client, engine = _option_c_app(readout)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。元気ですか。")
        engine.hold = lambda: wire.wait(lambda: wire.audio_handled >= 2)
        ws.send_bytes(_step_bytes(ACT_SPEAK))
        ws.send_bytes(_step_bytes(ACT_YIELD, 1))  # the user cuts in while the reply is being generated
        seen: list[dict] = []
        assert _until(ws, "yield", seen)["reason"] == "in_gen_barge_in"
        assert "reply.done" not in [m["type"] for m in seen]
        session = app.state.runtime.session
        assert [len(b) for b in engine.audio_blocks()] == [6, 6]  # the turn and the carried barge-in
        _assert_native_kv(session, engine)

        ws.send_json({"type": "playback.stopped", "spokenPrefix": "こん", "triggeredByYield": True})
        _until(ws, "listening.resumed")
        ws.send_bytes(_step_bytes(ACT_LISTEN, 2))
        assert _until(ws, "decision")["name"] == "ACT_LISTEN"
        assert len(engine.audio_blocks()[-1]) == 12
        _assert_native_kv(session, engine)


def test_server_main_wires_the_probe_bundle(readout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    TestClient, server = _client_modules()
    uvicorn = pytest.importorskip("uvicorn")
    built: list = []
    served: list = []

    def factory(cfg):
        built.append(cfg)
        return OptionCEngine()

    monkeypatch.setattr(llama_engine, "Gemma4AudioEngine", factory)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.append(app))
    argv = ["--model", "m", "--mmproj", "p", "--probe-dir", str(readout), "--speak-confirm", "2"]
    assert server.main(argv) == 0
    with TestClient(served[0]) as client:
        assert client.get("/health").json()["mode"] == "option_c"
    assert built[0].verify_control_tokens is False
    runtime = served[0].state.runtime
    assert runtime.session.probe is not None and runtime.session.cfg.speak_confirm_ticks == 2


def test_server_cli_overrides_beat_the_bundle_which_beats_the_defaults(tmp_path: Path) -> None:
    _, server = _client_modules()
    bundle = readout_bundle(
        tmp_path,
        listening_bias={"ACT_IDLE": 2.0, "ACT_SPEAK": 1.0},
        playing_bias={"ACT_YIELD": -0.25},
        logit_ema_alpha_listening=0.7,
        hysteresis={"onset_confirm_ticks": 2},
    )
    probe = OptionCProbe(bundle)
    base = ["--model", "m", "--mmproj", "p"]
    plain = server.build_session_config(server.parse_args(base), probe)
    assert (plain.listening_bias, plain.speech_onset_confirm_ticks) == ({ACT_IDLE: 2.0, ACT_SPEAK: 1.0}, 2)
    over = server.build_session_config(
        server.parse_args(
            base
            + ["--onset-confirm", "3", "--speak-confirm", "2", "--yield-confirm", "4"]
            + ["--listening-bias", '{"ACT_IDLE": 0.5}', "--playing-bias", '{"15": 1}']
        ),
        probe,
    )
    # A bias given on the command line replaces that state's whole bias, not single entries.
    assert (over.listening_bias, over.playing_bias) == ({ACT_IDLE: 0.5}, {ACT_YIELD: 1.0})
    assert (over.speech_onset_confirm_ticks, over.speak_confirm_ticks, over.yield_confirm_ticks) == (3, 2, 4)
    assert over.logit_ema_alpha_listening == 0.7
    default = server.build_session_config(server.parse_args(base))
    assert default == SessionConfig()
    for bad in ("[1]", "{", '{"ACT_NOPE": 1}', '{"ACT_IDLE": null}'):
        with pytest.raises(SystemExit):
            server.parse_args(base + ["--listening-bias", bad])


def test_server_health_reports_control_token_mode_without_a_probe() -> None:
    TestClient, server = _client_modules()
    with TestClient(server.create_app(StrictKVEngine())) as client:
        assert client.get("/health").json()["mode"] == "control_token"


def test_strict_option_c_oracles_can_fail(ensemble: Path) -> None:
    """Negative control: a decoded control token and a stale probe state must both be noticed."""
    engine = OptionCEngine()
    engine.decode_tokens([ACT_SPEAK])
    assert engine.control_tokens() == [ACT_SPEAK]
    h = OptionCHarness(Params(max_span=500), bundle=ensemble)
    h.apply("L")
    h.oracle.open(LISTENING)  # as if the runtime had carried this state over from an earlier span
    with pytest.raises(AssertionError, match="probe state diverged"):
        h.apply("L")


def test_a_yield_that_cut_in_while_the_reply_was_written_counts_as_heard_speech_even_before_the_onset_ticks(readout: Path) -> None:
    session, engine = _sealed(readout, yield_confirm_ticks=1, speech_onset_confirm_ticks=3)
    engine.say("".join(chr(0x3042 + i) for i in range(48)))
    result = session.generate_reply(pop_incoming_pcm=_once(level_pcm(ACT_YIELD, 1)))
    assert result.interrupted is True
    # Without the stop being marked as a yield, only confirmed speech keeps the carried audio as speech.
    carried = session.transition_playing_to_listening(spoken_prefix="", triggered_by_yield=False, interrupted_user_audio_n_tokens=6)
    assert carried > 0 and session.speech_seen_in_span
    _assert_native_kv(session, engine)
