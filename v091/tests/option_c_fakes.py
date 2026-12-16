"""CPU-only fakes for Option C: probe bundles on disk and a strict engine that yields hidden states.

The hidden state of a frame is a function of its PCM alone, as with a causal model: the peak level
picks one of three classes and the remaining dimensions describe the waveform. A test therefore
chooses a decision by choosing how loud it speaks, and every replay of a frame (lead-in, carryover,
in-generation probe) gives the probe the same input again.

The oracle side (`SpanOracle`) recomputes what the probe must answer from the frames of the live
span only, so state leaking across spans or turns shows up as a score mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from fsm_harness import TOKEN, Harness, StrictKVEngine
from tofu_duplex.probe import HEAD_CLASSES, LISTENING, PLAYING, OptionCProbe
from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    CONTROL_NAMES,
    PLAYING_ALLOWED,
    TURN_END,
    USER_TURN_ALLOWED,
    YIELD_FOLLOWUP_ALLOWED,
    pick_decision,
)
from tofu_duplex.session import DuplexSession

DIM = 8
CONTROL_IDS = frozenset(CONTROL_NAMES)
# Peak level of the PCM that asks for each decision; SPEAK and YIELD are the third class of a head.
LEVEL = {ACT_IDLE: 0.01, ACT_LISTEN: 0.12, ACT_SPEAK: 0.4, ACT_YIELD: 0.4}


def level_pcm(act: int, counter: int = 0, n_frames: int = 6) -> np.ndarray:
    """Tone whose level asks for `act`; `counter` changes the pitch so frames stay traceable."""
    t = np.arange(n_frames * AUDIO_FRAME_SAMPLES, dtype=np.float32) / 16000.0
    return (LEVEL[act] * np.sin(2.0 * np.pi * (200.0 + 7.0 * counter) * t)).astype(np.float32)


def embed_frame(frame: np.ndarray) -> np.ndarray:
    """`[DIM]` hidden state of one 40 ms frame."""
    peak = float(np.abs(frame).max())
    out = np.zeros(DIM, dtype=np.float32)
    out[0 if peak < 0.05 else 1 if peak < 0.25 else 2] = 10.0
    out[3] = float(np.sqrt(np.mean(frame * frame)))
    out[4] = 4.0 * float(np.mean(np.signbit(frame[1:]) != np.signbit(frame[:-1])))
    out[5] = float(np.abs(frame[: AUDIO_FRAME_SAMPLES // 2]).mean())
    out[6] = float(frame[7])
    return out


# ---------------------------------------------------------------- bundles
Member = tuple[dict, dict[str, np.ndarray]]


def readout_member(gain: float = 8.0) -> Member:
    """An MLP that names the class encoded in the frame level with a margin of about 20 nats."""
    eye = np.eye(DIM, dtype=np.float32)
    zero = np.zeros(DIM, dtype=np.float32)
    weights = {
        "body.0.weight": eye,
        "body.0.bias": zero,
        "body.1.weight": np.ones(DIM, dtype=np.float32),
        "body.1.bias": zero,
        "head.0.weight": eye,
        "head.0.bias": zero,
        "head.2.weight": gain * eye[:3],
        "head.2.bias": np.zeros(3, dtype=np.float32),
    }
    return {"arch": "mlp", "norm": "none", "hidden": DIM}, weights


def random_member(
    rng: np.random.Generator,
    arch: str,
    norm: str = "ln",
    hidden: int = 6,
    blocks: int = 1,
    out_scale: float = 1.0,
) -> Member:
    in_dim = DIM * blocks

    def r(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    w = {
        "body.0.weight": r(hidden, in_dim) / np.float32(np.sqrt(in_dim)),
        "body.0.bias": 0.1 * r(hidden),
        "body.1.weight": 1.0 + 0.2 * r(hidden),
        "body.1.bias": 0.1 * r(hidden),
    }
    spec: dict = {"arch": arch, "norm": norm, "hidden": hidden}
    if norm == "zs":
        w["mean"] = 0.2 * r(in_dim)
        w["std"] = np.abs(r(in_dim)) + 0.5
    if arch == "mlp":
        w.update({"head.0.weight": r(hidden, hidden), "head.0.bias": r(hidden)})
        w.update({"head.2.weight": out_scale * r(3, hidden), "head.2.bias": out_scale * r(3)})
    elif arch == "gru":
        w["gru.weight_ih_l0"] = r(3 * hidden, hidden)
        w["gru.bias_ih_l0"] = r(3 * hidden)
        w["gru.weight_hh_l0"] = r(3 * hidden, hidden)
        w["gru.bias_hh_l0"] = r(3 * hidden)
        w.update({"head.weight": out_scale * r(3, hidden), "head.bias": out_scale * r(3)})
    else:
        spec["dilations"] = [1, 2]
        for i in range(2):
            w[f"convs.{i}.weight"] = r(hidden, hidden, 3) / np.float32(np.sqrt(3 * hidden))
            w[f"convs.{i}.bias"] = 0.1 * r(hidden)
            w[f"norms.{i}.weight"] = 1.0 + 0.2 * r(hidden)
            w[f"norms.{i}.bias"] = 0.1 * r(hidden)
        w.update({"head.weight": out_scale * r(3, hidden), "head.bias": out_scale * r(3)})
    return spec, w


def nod_member(
    rng: np.random.Generator, arch: str, norm: str = "ln", hidden: int = 6, out_scale: float = 1.0, blocks: int = 1
) -> Member:
    """A random member whose last layer has the single output of a nod head."""
    spec, w = random_member(rng, arch, norm=norm, hidden=hidden, blocks=blocks, out_scale=out_scale)
    last = "head.2" if arch == "mlp" else "head"
    w[f"{last}.weight"] = w[f"{last}.weight"][:1]
    w[f"{last}.bias"] = w[f"{last}.bias"][:1]
    return spec, w


def constant_nod_member(value: float, hidden: int = 4) -> Member:
    """An MLP nod member that answers `value` whatever it hears (its last-layer weights are zero)."""
    weights = {
        "body.0.weight": np.ones((hidden, DIM), dtype=np.float32),
        "body.0.bias": np.zeros(hidden, dtype=np.float32),
        "body.1.weight": np.ones(hidden, dtype=np.float32),
        "body.1.bias": np.zeros(hidden, dtype=np.float32),
        "head.0.weight": np.zeros((hidden, hidden), dtype=np.float32),
        "head.0.bias": np.zeros(hidden, dtype=np.float32),
        "head.2.weight": np.zeros((1, hidden), dtype=np.float32),
        "head.2.bias": np.array([value], dtype=np.float32),
    }
    return {"arch": "mlp", "norm": "none", "hidden": hidden}, weights


def write_bundle(
    path: Path,
    listening: Sequence[Member],
    playing: Sequence[Member],
    feature_mode: str = "last1",
    nod: Sequence[Member] | None = None,
    **config: object,
) -> Path:
    """`nod` adds the v0.9.1 nod head (`heads.nod`, one output per member); `nod_threshold` goes in `config`."""
    path.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    heads = {}
    named = [(LISTENING, listening), (PLAYING, playing)] + ([("nod", nod)] if nod is not None else [])
    for name, members in named:
        for i, (_, weights) in enumerate(members):
            arrays.update({f"{name}.{i}.{key}": value for key, value in weights.items()})
        heads[name] = {"classes": list(HEAD_CLASSES.get(name, ("NOD",))), "members": [spec for spec, _ in members]}
    cfg = {"version": 1, "feature_mode": feature_mode, "embedding_dim": DIM, "heads": heads, **config}
    np.savez(path / "probe_weights.npz", **arrays)
    (path / "probe_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def readout_bundle(path: Path, **config: object) -> Path:
    return write_bundle(path, [readout_member()], [readout_member()], **config)


def ensemble_bundle(path: Path, seed: int = 0, alpha: float = 0.6, **config: object) -> Path:
    """Readout plus recurrent and convolutional members: decisions stay readable, scores depend on history."""
    rng = np.random.default_rng(seed)

    def members() -> list[Member]:
        return [readout_member(), random_member(rng, "gru", out_scale=0.6), random_member(rng, "tcn", out_scale=0.6)]

    return write_bundle(
        path,
        members(),
        members(),
        logit_ema_alpha_listening=alpha,
        logit_ema_alpha_playing=alpha,
        **config,
    )


# ---------------------------------------------------------------- engine
class OptionCEngine(StrictKVEngine):
    """Strict KV fake with hidden states. Logits are resolved when read, as sampled reply tokens."""

    n_embd_out = DIM

    def __init__(self, max_audio_span_tokens: int = 500) -> None:
        super().__init__(max_audio_span_tokens=max_audio_span_tokens)
        self.emb_by_sig: dict[bytes, np.ndarray] = {}
        self.decoded: list[int] = []
        self.hold: Callable[[], None] | None = None
        self.nonfinite = False
        self.closed = False
        self._frames: list[np.ndarray] = []
        self._reply_due = False

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        n = super().decode_tokens(tokens, compute_last_logits=False)
        if n:
            self.decoded.extend(int(t) for t in tokens)
            self._reply_due = compute_last_logits
        return n

    def rollback(self, pos: int) -> None:
        super().rollback(pos)
        self._reply_due = False

    def reset(self) -> None:
        super().reset()
        self._frames = []
        self._reply_due = False

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False, compute_embeddings: bool = False) -> int:
        first = len(self.push_log)
        n = super().push_audio_pcm(pcm_f32, flush_pad=flush_pad)
        pcm = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        frames = [embed_frame(pcm[i * AUDIO_FRAME_SAMPLES : (i + 1) * AUDIO_FRAME_SAMPLES]) for i in range(n)]
        self.emb_by_sig.update(zip(self.push_log[first:], frames))
        self._frames = frames if compute_embeddings else []
        self._reply_due = False
        return n

    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int:
        if not self.in_audio_span:
            raise RuntimeError("audio span is not open")
        self.push_audio_pcm(np.zeros(0, dtype=np.float32), flush_pad=True)
        self.in_audio_span = False
        return self.decode_tokens(tail_ids, compute_last_logits=compute_last_logits)

    def get_last_logits(self) -> np.ndarray:
        if self._reply_due:
            if self.hold is not None:
                hold, self.hold = self.hold, None
                hold()
            self._set_logits(self.generation.popleft() if self.generation else TURN_END)
            self._reply_due = False
        return super().get_last_logits()

    def get_last_n_embeddings(self, n: int) -> np.ndarray:
        if n > len(self._frames):
            raise RuntimeError(f"{n} hidden states requested, {len(self._frames)} were computed")
        out = np.stack(self._frames[-n:])
        return np.full_like(out, np.nan) if self.nonfinite else out

    def detokenize(self, token_ids: Sequence[int], special: bool = False) -> str:
        return "".join(self.token_to_piece(t, special=special) for t in token_ids)

    def say(self, text: str) -> None:
        self.generation.extend([self.tokenize(c)[0] for c in text] + [TURN_END])

    def control_tokens(self) -> list[int]:
        """Control IDs that were ever decoded as text, even if rolled back since."""
        return [t for t in self.decoded if t in CONTROL_IDS]

    def kv_text(self) -> str:
        return "".join(self.token_to_piece(int(v)) for kind, v in self.slots if kind == TOKEN)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "OptionCEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------- nod probe
# The value of a frame is a function of its zero-crossing rate (`embed_frame` dim 4), so a test picks it with the pitch.
NOD_THRESHOLD = 0.5
NOD_PITCH = {"u": 200.0, "o": 600.0, "e": 1000.0, "n": 1400.0}  # under / over / exactly the threshold / nan
NOD_VALUE = {"u": 0.25, "o": 0.75, "e": NOD_THRESHOLD, "n": float("nan")}


def nod_pcm(act: int, vclass: str, n_frames: int = 6) -> np.ndarray:
    """Tone whose level asks for `act` and whose pitch makes the nod head answer `NOD_VALUE[vclass]`."""
    t = np.arange(n_frames * AUDIO_FRAME_SAMPLES, dtype=np.float32) / 16000.0
    return (LEVEL[act] * np.sin(2.0 * np.pi * NOD_PITCH[vclass] * t)).astype(np.float32)


def nod_value_of(emb_frames: np.ndarray) -> float:
    rate = float(emb_frames[-1][4])
    return NOD_VALUE["u" if rate < 0.2 else "o" if rate < 0.4 else "e" if rate < 0.6 else "n"]


class NodProbe(OptionCProbe):
    """An `OptionCProbe` that answers `step_nod` from the pitch of the newest frame and logs every call it gets.

    `calls` holds `(kind, frames)` for each `step` (`"step:listening"`, `"step:playing"`), each `step_nod`
    (`"nod"`) and each `reset_state` (`"reset:<name or all>"`, no frames), in the order they came.
    """

    def __init__(self, bundle: Path, threshold: float = NOD_THRESHOLD, value_of: Callable | None = None) -> None:
        super().__init__(bundle)
        self.nod_threshold = threshold
        self._value_of = value_of or nod_value_of
        self.calls: list[tuple[str, np.ndarray | None]] = []

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        self.calls.append((f"step:{state_name}", np.array(emb_frames, copy=True)))
        return super().step(state_name, emb_frames)

    def step_nod(self, emb_frames: np.ndarray) -> float:
        self.calls.append(("nod", np.array(emb_frames, copy=True)))
        return self._value_of(np.asarray(emb_frames))

    def reset_state(self, state_name: str | None = None) -> None:
        self.calls.append((f"reset:{state_name or 'all'}", None))
        super().reset_state(state_name)

    def frames_of(self, kind: str) -> list[np.ndarray]:
        return [f for k, f in self.calls if k == kind and f is not None]


class RecordingEngine(OptionCEngine):
    """`OptionCEngine` that keeps the ordered list of the calls the session made on it."""

    LOGGED = (
        "reset", "checkpoint", "rollback", "decode_tokens", "open_audio_span", "push_audio_pcm",
        "close_audio_span", "get_last_logits", "get_last_n_embeddings",
    )  # fmt: skip

    def __init__(self, max_audio_span_tokens: int = 500) -> None:
        super().__init__(max_audio_span_tokens=max_audio_span_tokens)
        self.call_log: list[tuple] = []
        for name in self.LOGGED:
            setattr(self, name, self._logged(name, getattr(self, name)))

    def _logged(self, name: str, fn: Callable) -> Callable:
        def view(v: object) -> object:
            if isinstance(v, np.ndarray):
                return ("nd", v.shape, v.tobytes())
            return tuple(v) if isinstance(v, (list, tuple)) else v

        def wrapper(*args: object, **kwargs: object):
            self.call_log.append((name, tuple(view(a) for a in args), tuple((k, view(v)) for k, v in kwargs.items())))
            return fn(*args, **kwargs)

        return wrapper


# ---------------------------------------------------------------- oracle
class SpanOracle:
    """The scores a span must show: a freshly reset probe fed that span's frames and nothing else."""

    def __init__(self, bundle: Path, step_frames: int, alpha_listening: float, alpha_playing: float) -> None:
        self.probe = OptionCProbe(bundle)
        self.step_frames = step_frames
        self.alpha = {LISTENING: alpha_listening, PLAYING: alpha_playing}
        self.open(LISTENING)

    def open(self, state: str) -> None:
        self.state = state
        self.probe.reset_state()
        self.scores: dict[int, float] | None = None

    def hear(self, frames: Sequence[np.ndarray]) -> dict[int, float] | None:
        """One push of frames: ticks of `step_frames` aligned to the newest frame."""
        n = len(frames)
        start, end = 0, n % self.step_frames or self.step_frames
        while start < n:
            now = self.probe.step(self.state, np.stack(frames[start:end]))
            a = self.alpha[self.state]
            if self.scores is None or a >= 1.0:
                self.scores = now
            else:
                self.scores = {t: a * v + (1.0 - a) * self.scores[t] for t, v in now.items()}
            start, end = end, end + self.step_frames
        return self.scores


# ---------------------------------------------------------------- FSM harness
@dataclass
class OptionCHarness(Harness):
    """`Harness` for Option C: decisions come from the probe, and the span stays open until SPEAK."""

    bundle: Path | None = None
    probe_factory: Callable[[Path], OptionCProbe] = OptionCProbe
    engine_cls: type = OptionCEngine

    def __post_init__(self) -> None:
        assert self.bundle is not None
        probe = self.probe_factory(self.bundle)
        self.engine = self.engine_cls(max_audio_span_tokens=self.p.max_span)
        self.results = []
        cfg = replace(
            self.p.session_config(),
            step_frames=self.p.frames_per_tick,
            logit_ema_alpha_listening=probe.logit_ema_alpha_listening,
            logit_ema_alpha_playing=probe.logit_ema_alpha_playing,
        )
        self.session = DuplexSession(
            self.engine,
            system_text="固定",
            history=[],
            cfg=cfg,
            probe=probe,
        )
        self.session.start()
        self.oracle = SpanOracle(
            self.bundle, cfg.step_frames, cfg.logit_ema_alpha_listening, cfg.logit_ema_alpha_playing
        )
        self.turns = []
        self.span = []
        self.playing = []
        self.onset = None
        self.reply = ""
        self.counter = 0

    def _hear(self, sigs: Sequence[bytes]) -> dict[int, float] | None:
        return self.oracle.hear([self.engine.emb_by_sig[s] for s in sigs])

    def apply(self, action: str, check: bool = True) -> None:
        super().apply(action, check=False)
        if action == "reply":
            self.oracle.open(PLAYING)
        elif action == "text":
            # The comment turn borrowed the KV; the live span is replayed into a fresh probe state.
            self.oracle.open(PLAYING if self.ref.mode in ("play", "yielded") else LISTENING)
            self._hear(self.span)
        elif action in ("stop", "stop_trunc", "stop_yield", "stop_yield_trunc"):
            self.oracle.open(LISTENING)
            self._hear(self.span)
        if check:
            self.check()

    def _tick(self, act: int) -> None:
        engine, p = self.engine, self.p
        before = list(engine.slots)
        pushed_from = len(engine.push_log)
        playing = self.ref.mode in ("play", "yielded")
        allowed = PLAYING_ALLOWED if playing else (YIELD_FOLLOWUP_ALLOWED if self.ref.followup else USER_TURN_ALLOWED)
        self.counter += 1
        res = self.session.step_audio(level_pcm(act, self.counter, p.frames_per_tick))
        assert res is not None
        self.results.append(res)
        new = engine.push_log[pushed_from : pushed_from + p.frames_per_tick]
        assert len(new) == p.frames_per_tick

        scores = self._hear(new)
        raw = pick_decision(scores, allowed, {})
        assert res.raw_decision == raw
        assert res.logits_summary.keys() == set(allowed)
        for tid in allowed:
            assert abs(res.logits_summary[tid] - scores[tid]) < 1e-3, f"probe state diverged at {self.ref}"

        nxt, want_dec, want_drop = self.ref.tick(raw, p)
        assert (res.decision, res.dropped_idle) == (want_dec, want_drop), (
            f"FSM diverged for act={raw} state={self.ref}"
        )
        if playing:
            pre = len(self.playing)
            self.playing += new
            if raw in (ACT_LISTEN, ACT_YIELD) and self.onset is None:
                self.onset = pre
            elif raw == ACT_IDLE and self.ref.mode == "play":
                self.onset = None  # an ended backchannel is not carried; after a YIELD the mode is "yielded"
        self.span += new
        if want_drop:
            self.span = self.span[-p.lookback :]
            self.oracle.open(LISTENING)
            self._hear(self.span)
        closed = nxt.mode == "spoken"
        assert engine.in_audio_span is (not closed)
        if not closed:
            assert engine.audio_span_tokens == (len(self.span) - 1) % p.max_span + 1
            if not want_drop:
                # Nothing but the new audio is appended: no probe tail, no rollback.
                assert engine.slots[: len(before)] == before
        self.ref = nxt

    def check(self) -> None:
        assert self.engine.control_tokens() == [], "a control token reached the KV in Option C"
        super().check()
