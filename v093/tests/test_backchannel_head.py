"""Deterministic tests for the independent binary backchannel head and session gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from build_bc_labels import detect_internal_pauses_ms, roc_auc
from tofu_duplex.probe import BACKCHANNEL, BACKCHANNEL_CLASSES, HEAD_CLASSES, LISTENING, PLAYING, OptionCProbe
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, AUDIO_FRAME_SAMPLES, STEP_FRAMES, TURN_END
from tofu_duplex.session import DuplexSession, SessionConfig
from train_backchannel_probe import make_bc_labels_and_weights

DIM = 8
STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES
LEVEL = {ACT_IDLE: 0.01, ACT_LISTEN: 0.12, ACT_SPEAK: 0.4, ACT_YIELD: 0.4}


def tone(act: int, n_ticks: int = 1, bc_high: bool = False) -> np.ndarray:
    x = np.full(n_ticks * STEP_SAMPLES, LEVEL[act], dtype=np.float32)
    if bc_high:
        x[::AUDIO_FRAME_SAMPLES] *= -1.0
    return x


def embed_frame(frame: np.ndarray) -> np.ndarray:
    peak = float(np.abs(frame).max())
    out = np.zeros(DIM, dtype=np.float32)
    out[0 if peak < 0.05 else 1 if peak < 0.25 else 2] = 10.0
    out[3] = 10.0 if frame[0] < 0.0 else 0.0
    out[4] = float(np.sqrt(np.mean(frame * frame)))
    return out


class FakeCfg:
    max_audio_span_tokens = 500


class FakeBcEngine:
    n_embd_out = DIM

    def __init__(self) -> None:
        self.cfg = FakeCfg()
        self.vocab_size = 262144
        self.reset()

    def reset(self) -> None:
        self.kv: list[int] = []
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._frames: list[np.ndarray] = []

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        self.kv = self.kv[:pos]
        self.cur_pos = pos
        self.in_audio_span = False
        self.audio_span_tokens = 0

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        return [1000 + ord(ch) for ch in text]

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        return str(token_id)

    def is_eog(self, token_id: int) -> bool:
        return token_id == TURN_END

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        self.kv.extend(int(t) for t in tokens)
        self.cur_pos += len(tokens)
        return len(tokens)

    def get_last_logits(self) -> np.ndarray:
        return np.zeros(self.vocab_size, dtype=np.float32)

    def open_audio_span(self, prefix_ids: Sequence[int]) -> int:
        n = self.decode_tokens(prefix_ids, compute_last_logits=False)
        self.in_audio_span = True
        self.audio_span_tokens = 0
        return n

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False, compute_embeddings: bool = False) -> int:
        pcm = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        n = pcm.size // AUDIO_FRAME_SAMPLES
        frames = [embed_frame(pcm[i * AUDIO_FRAME_SAMPLES : (i + 1) * AUDIO_FRAME_SAMPLES]) for i in range(n)]
        self._frames = frames if compute_embeddings else []
        self.audio_span_tokens += n
        self.cur_pos += n
        return n

    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int:
        self.in_audio_span = False
        return self.decode_tokens(tail_ids, compute_last_logits=compute_last_logits)

    def get_last_n_embeddings(self, n: int) -> np.ndarray:
        if n > len(self._frames):
            raise RuntimeError(f"{n} hidden states requested, {len(self._frames)} computed")
        return np.stack(self._frames[-n:])


def readout_member() -> tuple[dict, dict[str, np.ndarray]]:
    eye = np.eye(DIM, dtype=np.float32)
    zero = np.zeros(DIM, dtype=np.float32)
    weights = {
        "body.0.weight": eye,
        "body.0.bias": zero,
        "body.1.weight": np.ones(DIM, dtype=np.float32),
        "body.1.bias": zero,
        "head.0.weight": eye,
        "head.0.bias": zero,
        "head.2.weight": 8.0 * eye[:3],
        "head.2.bias": np.zeros(3, dtype=np.float32),
    }
    return {"arch": "mlp", "norm": "none", "hidden": DIM}, weights


def constant_bc_member(positive_logit: float = 12.0) -> tuple[dict, dict[str, np.ndarray]]:
    eye = np.eye(DIM, dtype=np.float32)
    zero = np.zeros(DIM, dtype=np.float32)
    out_w = np.zeros((2, DIM), dtype=np.float32)
    weights = {
        "body.0.weight": eye,
        "body.0.bias": zero,
        "body.1.weight": np.ones(DIM, dtype=np.float32),
        "body.1.bias": zero,
        "head.0.weight": eye,
        "head.0.bias": zero,
        "head.2.weight": out_w,
        "head.2.bias": np.array([0.0, positive_logit], dtype=np.float32),
    }
    return {"arch": "mlp", "norm": "none", "hidden": DIM}, weights


def write_bundle(path: Path, bc_members: list[tuple[dict, dict[str, np.ndarray]]] | None = None, **config: object) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    heads = {}
    main = [readout_member()]
    for name in (LISTENING, PLAYING):
        for i, (_, weights) in enumerate(main):
            arrays.update({f"{name}.{i}.{k}": v for k, v in weights.items()})
        heads[name] = {"classes": list(HEAD_CLASSES[name]), "members": [spec for spec, _ in main]}
    if bc_members is not None:
        for i, (_, weights) in enumerate(bc_members):
            arrays.update({f"backchannel.{i}.{k}": v for k, v in weights.items()})
        heads[BACKCHANNEL] = {"classes": list(BACKCHANNEL_CLASSES), "members": [spec for spec, _ in bc_members]}
    cfg = {"version": 1, "feature_mode": "last1", "embedding_dim": DIM, "heads": heads, **config}
    np.savez(path / "probe_weights.npz", **arrays)
    (path / "probe_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def random_gru_bc_member(seed: int = 7, hidden: int = 6) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    def r(*shape: int) -> np.ndarray:
        return (0.2 * rng.standard_normal(shape)).astype(np.float32)
    weights = {
        "body.0.weight": r(hidden, DIM),
        "body.0.bias": r(hidden),
        "body.1.weight": 1.0 + 0.1 * r(hidden),
        "body.1.bias": 0.1 * r(hidden),
        "gru.weight_ih_l0": r(3 * hidden, hidden),
        "gru.bias_ih_l0": r(3 * hidden),
        "gru.weight_hh_l0": r(3 * hidden, hidden),
        "gru.bias_hh_l0": r(3 * hidden),
        "head.weight": r(2, hidden),
        "head.bias": r(2),
    }
    return {"arch": "gru", "norm": "ln", "hidden": hidden}, weights


def test_existing_bundle_without_backchannel_is_compatible(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path / "plain")
    probe = OptionCProbe(bundle)
    assert not probe.has_backchannel
    assert not any(k.startswith("backchannel_") for k in probe.session_config_overrides())
    with pytest.raises(RuntimeError):
        probe.step_backchannel(np.zeros((6, DIM), dtype=np.float32))


def test_gru_backchannel_torch_numpy_streaming_parity(tmp_path: Path) -> None:
    import torch
    import torch.nn.functional as F

    spec, weights = random_gru_bc_member()
    bundle = write_bundle(tmp_path / "bc", [ (spec, weights) ], backchannel_calibration={"threshold": 0.5, "ema_alpha": 0.85, "min_speech_ticks": 2, "cooldown_ticks": 3, "confirm_ticks": 1})
    probe = OptionCProbe(bundle)
    rng = np.random.default_rng(3)
    frames_seq = rng.standard_normal((9, 6, DIM)).astype(np.float32)
    got = np.array([probe.step_backchannel(x) for x in frames_seq], dtype=np.float32)

    state = {k: torch.from_numpy(v.copy()) for k, v in weights.items()}
    hidden = spec["hidden"]
    xs = []
    for x in frames_seq:
        feat = torch.from_numpy(x[-1].copy())[None, None].float()
        feat = F.layer_norm(feat, (DIM,))
        pre = F.linear(feat, state["body.0.weight"], state["body.0.bias"])
        pre = F.layer_norm(pre, (hidden,), state["body.1.weight"], state["body.1.bias"])
        xs.append(F.gelu(pre))
    xseq = torch.cat(xs, dim=1)
    gru = torch.nn.GRU(hidden, hidden, batch_first=True)
    gru.load_state_dict({k[len("gru."):]: v for k, v in state.items() if k.startswith("gru.")})
    out, _ = gru.eval()(xseq)
    logits = [F.linear(out[0, i], state["head.weight"], state["head.bias"]) for i in range(out.shape[1])]
    lp = F.log_softmax(torch.stack(logits), dim=-1)
    want = torch.exp(lp[:, 1]).detach().numpy()
    assert float(np.abs(got - want).max()) < 1e-5


def test_backchannel_reset_semantics(tmp_path: Path) -> None:
    bundle = write_bundle(tmp_path / "bc-reset", [random_gru_bc_member()])
    probe = OptionCProbe(bundle)
    x = np.ones((6, DIM), dtype=np.float32) * 0.1
    probe.step_backchannel(x)
    probe.step_backchannel(x)
    state_before = probe._backchannel_head._states[0].copy()
    assert np.abs(state_before).max() > 0.0
    probe.reset_state("playing")
    assert np.array_equal(probe._backchannel_head._states[0], state_before)
    probe.reset_state("listening")
    assert np.array_equal(probe._backchannel_head._states[0], np.zeros_like(state_before))
    probe.step_backchannel(x)
    assert np.abs(probe._backchannel_head._states[0]).max() > 0.0
    probe.reset_state(None)
    assert np.array_equal(probe._backchannel_head._states[0], np.zeros_like(state_before))


def make_session(bundle: Path, **cfg_overrides) -> DuplexSession:
    probe = OptionCProbe(bundle)
    cfg = SessionConfig(**probe.session_config_overrides())
    for k, v in cfg_overrides.items():
        setattr(cfg, k, v)
    sess = DuplexSession(FakeBcEngine(), system_text="", history=[], cfg=cfg, seed=1, probe=probe)
    sess.start(playing=False)
    return sess


def test_session_backchannel_fire_cooldown_and_refire(tmp_path: Path) -> None:
    bundle = write_bundle(
        tmp_path / "bc-live",
        [constant_bc_member()],
        backchannel_calibration={"threshold": 0.5, "ema_alpha": 1.0, "min_speech_ticks": 2, "cooldown_ticks": 3, "confirm_ticks": 1},
    )
    sess = make_session(bundle)
    outs = [sess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True) for _ in range(5)]
    assert [o.backchannel for o in outs] == [False, True, False, False, True]
    assert outs[1].backchannel_prob > 0.99


def test_session_backchannel_gates_non_listen_states_and_holds(tmp_path: Path) -> None:
    bundle = write_bundle(
        tmp_path / "bc-gates",
        [constant_bc_member()],
        backchannel_calibration={"threshold": 0.5, "ema_alpha": 1.0, "min_speech_ticks": 1, "cooldown_ticks": 3, "confirm_ticks": 1},
    )
    sess = make_session(bundle)
    idle_out = sess.step_audio(tone(ACT_IDLE, bc_high=True), auto=True)
    assert idle_out.decision == ACT_IDLE
    assert idle_out.backchannel is False

    sess = make_session(bundle)
    speak_out = sess.step_audio(tone(ACT_SPEAK, bc_high=True), auto=True)
    assert speak_out.decision == ACT_SPEAK
    assert speak_out.backchannel is False

    sess = make_session(bundle)
    held = sess.step_audio(tone(ACT_SPEAK, bc_high=True), auto=True, veto_speak=True)
    assert held.decision == ACT_LISTEN
    assert held.speak_held is True
    assert held.backchannel is False

    probe = OptionCProbe(bundle)
    cfg = SessionConfig(**probe.session_config_overrides())
    psess = DuplexSession(FakeBcEngine(), system_text="", history=[], cfg=cfg, seed=1, probe=probe)
    psess.start(playing=True)
    playing_out = psess.step_audio(tone(ACT_LISTEN, bc_high=True), auto=True)
    assert playing_out.backchannel is False


def test_backchannel_head_does_not_change_fsm_decisions(tmp_path: Path) -> None:
    plain = write_bundle(tmp_path / "plain-same")
    with_bc = write_bundle(
        tmp_path / "bc-same",
        [constant_bc_member()],
        backchannel_calibration={"threshold": 0.5, "ema_alpha": 1.0, "min_speech_ticks": 2, "cooldown_ticks": 3, "confirm_ticks": 1},
    )
    chunks = [tone(ACT_IDLE), tone(ACT_IDLE), tone(ACT_LISTEN, bc_high=True), tone(ACT_LISTEN, bc_high=True), tone(ACT_IDLE)]
    rows = []
    for bundle in (plain, with_bc):
        sess = make_session(bundle)
        got = []
        for x in chunks:
            r = sess.step_audio(x, auto=True)
            got.append((r.decision, r.raw_decision, r.dropped_idle, r.fallback_speak, sess.speech_seen_in_span))
        rows.append(got)
    assert rows[0] == rows[1]


def test_detect_internal_pauses_deterministic_and_boundaries() -> None:
    sr = 16000
    t = np.arange(int(8 * sr), dtype=np.float32) / sr
    pcm = np.zeros_like(t)
    def speech(a: float, b: float) -> None:
        ia, ib = int(a * sr), int(b * sr)
        pcm[ia:ib] = 0.12 * np.sin(2.0 * np.pi * 220.0 * t[: ib - ia])
    speech(0.0, 1.5)
    speech(1.7, 2.5)
    speech(2.7, 4.9)
    speech(5.1, 7.8)
    events = detect_internal_pauses_ms(pcm)
    assert events == detect_internal_pauses_ms(pcm)
    assert events[0] == [1500.0, 1700.0]
    assert len(events) == 2
    assert events[1] == [4900.0, 5100.0]

    short = np.zeros(int(4 * sr), dtype=np.float32)
    short[: int(1.5 * sr)] = 0.1
    short[int(1.66 * sr) :] = 0.1
    assert detect_internal_pauses_ms(short) == []

    early = np.zeros(int(4 * sr), dtype=np.float32)
    early[: int(1.0 * sr)] = 0.1
    early[int(1.2 * sr) :] = 0.1
    assert detect_internal_pauses_ms(early) == []

    no_trailing = np.zeros(int(3 * sr), dtype=np.float32)
    no_trailing[: int(1.5 * sr)] = 0.1
    no_trailing[int(1.7 * sr) : int(2.0 * sr)] = 0.1
    assert detect_internal_pauses_ms(no_trailing) == []


def test_bc_label_boundaries_and_weights() -> None:
    t_ms = (np.arange(10, dtype=np.float32) + 1.0) * 240.0
    ent = {"bc_events_ms": [[1000.0, 1200.0]], "subtype": "listen_pause"}
    y, w = make_bc_labels_and_weights({}, t_ms, ent, 3.0, 2.0)
    assert y[3] == -100  # 960 ms: immediately before the event
    assert y[4] == 1     # 1200 ms
    assert y[5] == 1     # 1440 ms: event end + 240 ms grace
    assert y[6] == -100  # 1680 ms: immediately after the grace window
    assert w[y == -100].max() == 0.0

    early_ent = {"bc_events_ms": [[300.0, 500.0]], "subtype": "listen_pause"}
    y2, _ = make_bc_labels_and_weights({}, t_ms, early_ent, 3.0, 2.0)
    assert not (y2[:5] == 1).any()

    hard = {"speak_end_pause_ms": [1200.0, 1600.0], "subtype": "speak_tts"}
    y3, w3 = make_bc_labels_and_weights({}, t_ms, hard, 3.0, 2.0)
    assert (y3[t_ms >= 1200.0] == 0).all()
    assert (w3[t_ms >= 1200.0] == 3.0).all()

    mid = {"subtype": "listen_mid_tts"}
    meta = {"lead_in_ms": 480.0, "speech_end_ms": 1440.0}
    y4, w4 = make_bc_labels_and_weights(meta, t_ms, mid, 3.0, 2.0)
    assert w4[(t_ms > 480.0) & (t_ms <= 1440.0)].max() == 2.0
    assert (y4 == 0).all()


def test_roc_auc_deterministic() -> None:
    assert roc_auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert roc_auc([0.0, 1.0], [2.0, 3.0]) == 0.0
    assert roc_auc([1.0], [1.0]) == 0.5
    assert roc_auc([], [1.0]) is None
