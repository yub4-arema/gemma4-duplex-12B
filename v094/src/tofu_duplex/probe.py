"""Option C: pure-NumPy causal probe over frozen Gemma 4 audio-frame hidden states (`v09`).

A probe bundle is a directory holding `probe_weights.npz` and `probe_config.json`. Each head
is an ensemble of MLP / 1-layer GRU / causal dilated 1D-conv members; its output is the mean
of the members' log-softmax, keyed by decision ID. One `step_*` call is one decision tick
and takes the hidden states of the audio frames heard in that tick.

The runtime needs NumPy only. `torch` is imported lazily by the two export helpers:

    python -m tofu_duplex.probe <candidate_dir> <bundle_dir>
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, CONTROL_NAMES

LISTENING = "listening"
PLAYING = "playing"
BACKCHANNEL = "backchannel"
STATE_NAMES = (LISTENING, PLAYING)
BACKCHANNEL_CLASSES = ("NO_BACKCHANNEL", "ACT_BACKCHANNEL")

BUNDLE_VERSION = 1
CONFIG_FILE = "probe_config.json"
WEIGHTS_FILE = "probe_weights.npz"

FEATURE_BLOCKS = {"last1": 1, "pool6_mean_last": 2, "pool6_mean_last_delta": 3}
ARCHITECTURES = ("mlp", "gru", "tcn")
NORMS = ("ln", "l2", "zs", "none")
HEAD_CLASSES = {
    LISTENING: ("ACT_IDLE", "ACT_LISTEN", "ACT_SPEAK"),
    PLAYING: ("ACT_IDLE", "ACT_LISTEN", "ACT_YIELD"),
}
# Metadata only: named in the bundle so a v09.2 head can claim the slot; nothing emits it yet.
RESERVED_CLASSES = {LISTENING: ("ACT_BACKCHANNEL",), PLAYING: ()}

_ACT_IDS = {name: tid for tid, name in CONTROL_NAMES.items() if name.startswith("ACT_")}
_HEAD_IDS = {
    LISTENING: (ACT_IDLE, ACT_LISTEN, ACT_SPEAK),
    PLAYING: (ACT_IDLE, ACT_LISTEN, ACT_YIELD),
}
_LN_EPS = 1e-5
_TCN_KERNEL = 3


def parse_bias(raw: Mapping[Any, Any] | str | None) -> dict[int, float] | None:
    """Turn `{"ACT_IDLE": 2.0}` / `{"9": 2.0}` (or their JSON text) into `{decision_id: bias}`."""
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Bias must be a JSON object, got {type(raw).__name__}")
    out: dict[int, float] = {}
    for key, value in raw.items():
        tid = _ACT_IDS.get(str(key))
        if tid is None:
            if str(key).isdigit() and int(key) in _ACT_IDS.values():
                tid = int(key)
            else:
                raise ValueError(f"Unknown decision in bias: {key!r}; expected one of {sorted(_ACT_IDS)}")
        out[tid] = float(value)
    return out


# ---------------------------------------------------------------- NumPy primitives
def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7); NumPy has no `erf`."""
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.copysign(1.0 - poly * np.exp(-a * a), x)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x * 0.70710678118654752))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layer_norm(x: np.ndarray) -> np.ndarray:
    d = x - x.mean(axis=-1, keepdims=True)
    return d / np.sqrt(np.mean(d * d, axis=-1, keepdims=True) + _LN_EPS)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _linear(weight: np.ndarray, x: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Member-wise linear layer: `weight [M,O,I]`, `x [M,I]`, `bias [M,O]` -> `[M,O]`."""
    return np.matmul(weight, x[..., None])[..., 0] + bias


def _copy_state_tree(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return [_copy_state_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_state_tree(item) for item in value)
    if isinstance(value, dict):
        return {key: _copy_state_tree(item) for key, item in value.items()}
    return value


class _Group:
    """Ensemble members sharing architecture, width and input norm, evaluated as one batch."""

    def __init__(self, members: Sequence[dict[str, Any]], weights: Sequence[dict[str, np.ndarray]], n_classes: int = 3) -> None:
        first = members[0]
        self.arch: str = first["arch"]
        self.norm: str = first["norm"]
        self.hidden = int(first["hidden"])
        self.dilations = tuple(int(d) for d in first.get("dilations", ()))
        self.size = len(members)

        if self.arch == "tcn":
            # Why not default to no dilations: the convolutions would be skipped without any error.
            n_convs = sum(k.startswith("convs.") and k.endswith(".weight") for k in weights[0])
            if len(self.dilations) != n_convs or not self.dilations or min(self.dilations) < 1:
                raise ValueError(f"TCN member needs one positive dilation per convolution, got {self.dilations}")

        def stack(key: str) -> np.ndarray:
            return np.ascontiguousarray(np.stack([w[key] for w in weights]), dtype=np.float32)

        # The body matrices are joined row-wise so that one BLAS `gemv` serves the whole group.
        self.body_w = stack("body.0.weight").reshape(self.size * self.hidden, -1)
        self.body_b = stack("body.0.bias")
        self.ln_w = stack("body.1.weight")
        self.ln_b = stack("body.1.bias")
        if self.norm == "zs":
            self.mean = stack("mean")
            self.std = stack("std")
        if self.arch == "mlp":
            self.out1_w, self.out1_b = stack("head.0.weight"), stack("head.0.bias")
            self.out_w, self.out_b = stack("head.2.weight"), stack("head.2.bias")
        elif self.arch == "gru":
            self.wi, self.bi = stack("gru.weight_ih_l0"), stack("gru.bias_ih_l0")
            self.wh, self.bh = stack("gru.weight_hh_l0"), stack("gru.bias_hh_l0")
            head = "head.1" if "head.1.weight" in weights[0] else "head"
            self.out_w, self.out_b = stack(f"{head}.weight"), stack(f"{head}.bias")
        else:
            self.convs = []
            for i in range(len(self.dilations)):
                w = stack(f"convs.{i}.weight")  # [M, H_out, H_in, K]
                # Columns reordered to (tap, channel) to match a flattened [tap, channel] window.
                w = np.ascontiguousarray(w.transpose(0, 1, 3, 2)).reshape(self.size, self.hidden, -1)
                self.convs.append(
                    (w, stack(f"convs.{i}.bias"), stack(f"norms.{i}.weight"), stack(f"norms.{i}.bias"))
                )
            self.out_w, self.out_b = stack("head.weight"), stack("head.bias")
        if self.out_w.shape[1] != n_classes or self.out_b.shape[1:] != (n_classes,):
            raise ValueError(f"Probe members must output {n_classes} classes, got {self.out_w.shape[1]}")

    def initial_state(self) -> Any:
        if self.arch == "gru":
            return np.zeros((self.size, self.hidden), dtype=np.float32)
        if self.arch == "tcn":
            return [
                np.zeros((self.size, (_TCN_KERNEL - 1) * d, self.hidden), dtype=np.float32) for d in self.dilations
            ]
        return None

    def _body(self, feats: np.ndarray) -> np.ndarray:
        """`feats [blocks, D]` -> `[M, H]` (input norm per block, linear, LayerNorm, GELU)."""
        m, h = self.size, self.hidden
        if self.norm == "zs":
            x = np.clip((feats.reshape(-1) - self.mean) / self.std, -8.0, 8.0)
            pre = _linear(self.body_w.reshape(m, h, -1), x.astype(np.float32, copy=False), self.body_b)
        else:
            if self.norm == "ln":
                feats = _layer_norm(feats)
            elif self.norm == "l2":
                norms = np.maximum(np.linalg.norm(feats, axis=-1, keepdims=True), 1e-12)
                feats = feats / norms * np.float32(np.sqrt(feats.shape[-1]))
            pre = (self.body_w @ feats.reshape(-1)).reshape(m, h) + self.body_b
        return _gelu(_layer_norm(pre) * self.ln_w + self.ln_b)

    def step(self, feats: np.ndarray, state: Any) -> tuple[np.ndarray, Any]:
        """One causal tick: returns `[M, n_classes]` logits and the next streaming state."""
        x = self._body(feats)
        if self.arch == "mlp":
            return _linear(self.out_w, _gelu(_linear(self.out1_w, x, self.out1_b)), self.out_b), None
        if self.arch == "gru":
            gi = _linear(self.wi, x, self.bi)
            gh = _linear(self.wh, state, self.bh)
            n = self.hidden
            r = _sigmoid(gi[:, :n] + gh[:, :n])
            z = _sigmoid(gi[:, n : 2 * n] + gh[:, n : 2 * n])
            cand = np.tanh(gi[:, 2 * n :] + r * gh[:, 2 * n :])
            h = (1.0 - z) * cand + z * state
            return _linear(self.out_w, h, self.out_b), h
        next_state = []
        for dilation, buf, (w, b, ln_w, ln_b) in zip(self.dilations, state, self.convs):
            window = np.concatenate([buf, x[:, None, :]], axis=1)
            next_state.append(window[:, 1:])
            taps = window[:, ::dilation].reshape(self.size, -1)
            x = _layer_norm(x + _gelu(_linear(w, taps, b))) * ln_w + ln_b
        return _linear(self.out_w, x, self.out_b), next_state


class _Head:
    """One FSM state's ensemble plus its causal streaming state."""

    def __init__(self, spec: dict[str, Any], weights: Any, prefix: str, feature_mode: str, dim: int) -> None:
        self.feature_mode = feature_mode
        self.dim = dim
        members = spec["members"]
        if not members:
            raise ValueError(f"Probe head {prefix!r} has no members")
        grouped: dict[tuple[Any, ...], list[int]] = {}
        for i, m in enumerate(members):
            if m["arch"] not in ARCHITECTURES:
                raise ValueError(f"Unsupported probe architecture: {m['arch']!r}")
            if m["norm"] not in NORMS:
                raise ValueError(f"Unsupported probe input norm: {m['norm']!r}")
            grouped.setdefault((m["arch"], m["norm"], m["hidden"], tuple(m.get("dilations", ()))), []).append(i)
        self.n_classes = len(spec["classes"])
        self.groups: list[_Group] = []
        for indices in grouped.values():
            tensors = []
            for i in indices:
                head_prefix = f"{prefix}.{i}."
                tensors.append(
                    {k[len(head_prefix) :]: weights[k] for k in weights.files if k.startswith(head_prefix)}
                )
                in_dim = tensors[-1]["body.0.weight"].shape[1]
                if in_dim != dim * FEATURE_BLOCKS[feature_mode]:
                    raise ValueError(
                        f"Probe member {head_prefix} expects {in_dim} inputs, but feature_mode "
                        f"{feature_mode!r} with embedding_dim {dim} gives {dim * FEATURE_BLOCKS[feature_mode]}"
                    )
            self.groups.append(_Group([members[i] for i in indices], tensors, self.n_classes))
        self.reset()

    def reset(self) -> None:
        self._states = [g.initial_state() for g in self.groups]
        self._prev_last: np.ndarray | None = None

    def snapshot_state(self) -> dict[str, Any]:
        """Deep-copy every streaming array that `step()` would advance."""
        return {
            "group_states": [_copy_state_tree(state) for state in self._states],
            "prev_last": _copy_state_tree(self._prev_last),
        }

    def clone_state(self) -> dict[str, Any]:
        return self.snapshot_state()

    def _clone_for_peek(self) -> _Head:
        clone = copy.copy(self)
        state = self.snapshot_state()
        clone._states = state["group_states"]
        clone._prev_last = state["prev_last"]
        return clone

    def peek(self, emb_frames: np.ndarray) -> np.ndarray:
        """Evaluate one tick on a cloned streaming state without advancing this head."""
        return self._clone_for_peek().step(emb_frames)

    def _features(self, frames: np.ndarray) -> np.ndarray:
        """`[n, D]` frame states of one tick -> `[blocks, D]` probe input."""
        last = frames[-1]
        if self.feature_mode == "last1":
            return last[None]
        blocks = [frames.mean(axis=0), last]
        if self.feature_mode == "pool6_mean_last_delta":
            # Change of the last frame since the previous tick; zero on the first tick of a span.
            blocks.append(last - (last if self._prev_last is None else self._prev_last))
            self._prev_last = last.copy()
        return np.stack(blocks)

    def step(self, emb_frames: np.ndarray) -> np.ndarray:
        frames = np.asarray(emb_frames, dtype=np.float32)
        if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] != self.dim:
            raise ValueError(f"Expected emb_frames [n>=1, {self.dim}], got {frames.shape}")
        if not np.isfinite(frames).all():
            # Why not run the members: "zs" clipping turns Inf into finite scores, and NaN would stay in their state.
            return np.full(self.n_classes, np.nan, dtype=np.float32)
        feats = self._features(frames)
        logits = []
        for i, group in enumerate(self.groups):
            out, self._states[i] = group.step(feats, self._states[i])
            logits.append(out)
        return _log_softmax(np.concatenate(logits)).mean(axis=0)


class OptionCProbe:
    """Streaming LISTENING / PLAYING turn-taking probe loaded from a bundle directory."""

    def __init__(self, bundle_dir: str | Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        config = json.loads((self.bundle_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        if int(config.get("version", -1)) != BUNDLE_VERSION:
            raise ValueError(f"Unsupported probe bundle version: {config.get('version')!r}")
        self.config: dict[str, Any] = config
        self.version = BUNDLE_VERSION
        self.feature_mode = str(config["feature_mode"])
        if self.feature_mode not in FEATURE_BLOCKS:
            raise ValueError(f"Unsupported feature_mode: {self.feature_mode!r}")
        self.embedding_dim = int(config["embedding_dim"])
        self.listening_bias = parse_bias(config.get("listening_bias")) or {}
        self.playing_bias = parse_bias(config.get("playing_bias")) or {}
        self.logit_ema_alpha_listening = float(config.get("logit_ema_alpha_listening", 1.0))
        self.logit_ema_alpha_playing = float(config.get("logit_ema_alpha_playing", 1.0))
        self.hysteresis: dict[str, int] = {k: int(v) for k, v in config.get("hysteresis", {}).items()}
        for alpha in (self.logit_ema_alpha_listening, self.logit_ema_alpha_playing):
            if not 0.0 < alpha <= 1.0:  # also false for NaN
                raise ValueError(f"Probe EMA alpha must be in (0, 1], got {alpha}")
        if not np.isfinite([*self.listening_bias.values(), *self.playing_bias.values()]).all():
            raise ValueError("Probe calibration bias must be finite")

        with np.load(self.bundle_dir / WEIGHTS_FILE, allow_pickle=False) as weights:
            for key in weights.files:
                if not np.isfinite(weights[key]).all():
                    raise ValueError(f"Probe weights {key!r} contain NaN or Inf")
            self._heads: dict[str, _Head] = {}
            for name in STATE_NAMES:
                spec = config["heads"][name]
                if tuple(spec["classes"]) != HEAD_CLASSES[name]:
                    raise ValueError(f"Head {name!r} must output {HEAD_CLASSES[name]}, got {spec['classes']}")
                self._heads[name] = _Head(spec, weights, name, self.feature_mode, self.embedding_dim)
            self._backchannel_head: _Head | None = None
            self.backchannel_calibration: dict[str, float | int] = {}
            if BACKCHANNEL in config.get("heads", {}):
                spec = config["heads"][BACKCHANNEL]
                if tuple(spec["classes"]) != BACKCHANNEL_CLASSES:
                    raise ValueError(f"Head {BACKCHANNEL!r} must output {BACKCHANNEL_CLASSES}, got {spec['classes']}")
                self._backchannel_head = _Head(spec, weights, BACKCHANNEL, self.feature_mode, self.embedding_dim)
                bc_cal = config.get("backchannel_calibration") or {}
                release_raw = bc_cal.get("release_threshold")
                cal: dict[str, float | int | None] = {
                    "threshold": float(bc_cal.get("threshold", 0.50)),
                    "release_threshold": float(release_raw) if release_raw is not None else None,
                    "ema_alpha": float(bc_cal.get("ema_alpha", 0.85)),
                    "min_speech_ticks": int(bc_cal.get("min_speech_ticks", 5)),
                    "cooldown_ticks": int(bc_cal.get("cooldown_ticks", 12)),
                    "confirm_ticks": int(bc_cal.get("confirm_ticks", 1)),
                }
                vals = [cal["threshold"], cal["ema_alpha"], cal["min_speech_ticks"], cal["cooldown_ticks"], cal["confirm_ticks"]]
                if cal["release_threshold"] is not None:
                    vals.append(cal["release_threshold"])
                if not np.isfinite(np.array(vals, dtype=np.float64)).all():
                    raise ValueError("Backchannel calibration must be finite")
                if not 0.0 < float(cal["threshold"]) < 1.0:
                    raise ValueError(f"backchannel threshold must be in (0, 1), got {cal['threshold']}")
                if cal["release_threshold"] is not None and not (0.0 <= float(cal["release_threshold"]) < float(cal["threshold"])):
                    raise ValueError(
                        f"backchannel release_threshold must be in [0, threshold), got {cal['release_threshold']}"
                    )
                if not 0.0 < float(cal["ema_alpha"]) <= 1.0:
                    raise ValueError(f"backchannel ema_alpha must be in (0, 1], got {cal['ema_alpha']}")
                for key in ("min_speech_ticks", "cooldown_ticks", "confirm_ticks"):
                    if int(cal[key]) < 1:
                        raise ValueError(f"backchannel {key} must be >= 1, got {cal[key]}")
                self.backchannel_calibration = cal

    @property
    def has_backchannel(self) -> bool:
        return self._backchannel_head is not None

    def step_backchannel(self, emb_frames: np.ndarray) -> float:
        if self._backchannel_head is None:
            raise RuntimeError("Probe bundle has no backchannel head")
        scores = self._backchannel_head.step(emb_frames)
        return float(np.exp(scores[1])) if np.isfinite(scores).all() else float("nan")

    def session_config_overrides(self) -> dict[str, Any]:
        """Calibration and hysteresis of this bundle as `SessionConfig` keyword arguments."""
        out: dict[str, Any] = {
            "listening_bias": dict(self.listening_bias),
            "playing_bias": dict(self.playing_bias),
            "logit_ema_alpha_listening": self.logit_ema_alpha_listening,
            "logit_ema_alpha_playing": self.logit_ema_alpha_playing,
        }
        for key, field_name in (
            ("onset_confirm_ticks", "speech_onset_confirm_ticks"),
            ("speak_confirm_ticks", "speak_confirm_ticks"),
            ("yield_confirm_ticks", "yield_confirm_ticks"),
        ):
            if key in self.hysteresis:
                out[field_name] = self.hysteresis[key]
        if self.has_backchannel:
            cal = self.backchannel_calibration
            out.update(
                backchannel_threshold=cal["threshold"],
                backchannel_release_threshold=cal.get("release_threshold"),
                backchannel_ema_alpha=cal["ema_alpha"],
                backchannel_min_speech_ticks=cal["min_speech_ticks"],
                backchannel_cooldown_ticks=cal["cooldown_ticks"],
                backchannel_confirm_ticks=cal["confirm_ticks"],
            )
        return out

    def reset_state(self, state_name: str | None = None) -> None:
        """Forget the streaming state of one head (`"listening"` / `"playing"` / `"backchannel"`), or of all."""
        if state_name is None:
            names = list(STATE_NAMES)
            if self._backchannel_head is not None:
                names.append(BACKCHANNEL)
        elif state_name == BACKCHANNEL:
            names = [BACKCHANNEL] if self._backchannel_head is not None else []
        elif state_name == LISTENING:
            names = [LISTENING]
            if self._backchannel_head is not None:
                names.append(BACKCHANNEL)
        else:
            names = [state_name]
        for name in names:
            if name == BACKCHANNEL:
                if self._backchannel_head is not None:
                    self._backchannel_head.reset()
            else:
                self._heads[name].reset()

    def _head_for_state(self, state: str) -> _Head:
        if state == BACKCHANNEL:
            if self._backchannel_head is None:
                raise RuntimeError("Probe bundle has no backchannel head")
            return self._backchannel_head
        return self._heads[state]

    def snapshot_state(self, state: str | None = None) -> dict[str, Any]:
        """Deep-copy the streaming state of one head, or of every head when `state` is None."""
        if state is not None:
            return self._head_for_state(state).snapshot_state()
        out = {name: head.snapshot_state() for name, head in self._heads.items()}
        if self._backchannel_head is not None:
            out[BACKCHANNEL] = self._backchannel_head.snapshot_state()
        return out

    def clone_state(self, state: str | None = None) -> dict[str, Any]:
        return self.snapshot_state(state)

    def peek(self, embeddings: np.ndarray, state: str) -> dict[int, float]:
        """Evaluate one decision tick on a cloned state, leaving this probe bit-for-bit unchanged."""
        scores = self._heads[state].peek(embeddings)
        return {tid: float(v) for tid, v in zip(_HEAD_IDS[state], scores)}

    def peek_backchannel(self, embeddings: np.ndarray) -> float:
        if self._backchannel_head is None:
            raise RuntimeError("Probe bundle has no backchannel head")
        scores = self._backchannel_head.peek(embeddings)
        return float(np.exp(scores[1])) if np.isfinite(scores).all() else float("nan")

    def peek_with_backchannel(self, embeddings: np.ndarray, state: str) -> tuple[dict[int, float], float | None]:
        scores = self.peek(embeddings, state)
        return scores, self.peek_backchannel(embeddings) if self._backchannel_head is not None else None

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        scores = self._heads[state_name].step(emb_frames)
        return {tid: float(v) for tid, v in zip(_HEAD_IDS[state_name], scores)}

    def step_listening(self, emb_frames: np.ndarray) -> dict[int, float]:
        return self.step(LISTENING, emb_frames)

    def step_playing(self, emb_frames: np.ndarray) -> dict[int, float]:
        return self.step(PLAYING, emb_frames)


# ---------------------------------------------------------------- export (needs torch)
def _torch_reference_logits(member: dict[str, Any], state: dict[str, Any], feats: Any) -> Any:
    """Whole-sequence PyTorch forward of one member: `feats [T, blocks, D]` -> `[T, 3]`."""
    import torch
    import torch.nn.functional as F

    norm = member["norm"]
    x = feats
    if norm == "ln":
        x = F.layer_norm(x, (x.shape[-1],))
    elif norm == "l2":
        x = F.normalize(x, dim=-1) * (x.shape[-1] ** 0.5)
    x = x.reshape(x.shape[0], -1)
    if norm == "zs":
        x = ((x - state["mean"]) / state["std"]).clamp(-8.0, 8.0)

    def linear(t: Any, name: str) -> Any:
        return F.linear(t, state[f"{name}.weight"], state[f"{name}.bias"])

    def layer_norm(t: Any, name: str) -> Any:
        return F.layer_norm(t, (t.shape[-1],), state[f"{name}.weight"], state[f"{name}.bias"])

    h = F.gelu(layer_norm(linear(x, "body.0"), "body.1"))
    if member["arch"] == "mlp":
        return linear(F.gelu(linear(h, "head.0")), "head.2")
    if member["arch"] == "gru":
        gru = torch.nn.GRU(member["hidden"], member["hidden"], batch_first=True)
        gru.load_state_dict({k[len("gru.") :]: v for k, v in state.items() if k.startswith("gru.")})
        out, _ = gru.eval()(h[None])
        return linear(out[0], "head.1" if "head.1.weight" in state else "head")
    for i, dilation in enumerate(member["dilations"]):
        padded = F.pad(h.T[None], ((_TCN_KERNEL - 1) * dilation, 0))
        conv = F.conv1d(padded, state[f"convs.{i}.weight"], state[f"convs.{i}.bias"], dilation=dilation)
        h = layer_norm(h + F.gelu(conv[0].T), f"norms.{i}")
    return linear(h, "head")


def export_torch_probe_to_npz(
    members_pt: str | Path,
    dst_dir: str | Path,
    *,
    listening_bias: Mapping[Any, float] | None = None,
    playing_bias: Mapping[Any, float] | None = None,
    logit_ema_alpha_listening: float = 1.0,
    logit_ema_alpha_playing: float = 1.0,
    hysteresis: Mapping[str, int] | None = None,
    feature_mode: str = "last1",
) -> Path:
    """Convert a `members.pt` (`{"listen": [...], "play": [...]}`) into a NumPy probe bundle."""
    import torch

    if feature_mode not in FEATURE_BLOCKS:
        raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")
    members = torch.load(members_pt, map_location="cpu", weights_only=True)
    arrays: dict[str, np.ndarray] = {}
    heads: dict[str, Any] = {}
    dim = 0
    for name, source in ((LISTENING, "listen"), (PLAYING, "play")):
        specs = []
        for i, member in enumerate(members[source]):
            cfg, state = member["cfg"], member["state"]
            arch = "gru" if cfg["arch"] == "proto" else cfg["arch"]
            if arch not in ARCHITECTURES:
                raise ValueError(f"Unsupported probe architecture: {cfg['arch']!r}")
            if cfg.get("ac"):
                raise ValueError("Probes with acoustic side features (`ac`) are not supported by the runtime")
            spec = {"arch": arch, "norm": cfg["norm"], "hidden": int(cfg["hidden"])}
            if arch == "tcn":
                spec["dilations"] = [1, 2]
            specs.append(spec)
            dim = int(state["body.0.weight"].shape[1]) // FEATURE_BLOCKS[feature_mode]
            for key, tensor in state.items():
                if key.startswith("ac_") or (key in ("mean", "std") and cfg["norm"] != "zs"):
                    continue
                arrays[f"{name}.{i}.{key}"] = tensor.detach().cpu().numpy().astype(np.float32)
        heads[name] = {
            "architecture": specs[0]["arch"] if len(specs) == 1 else "ensemble",
            "classes": list(HEAD_CLASSES[name]),
            "reserved_classes": list(RESERVED_CLASSES[name]),
            "members": specs,
        }

    def by_name(bias: Mapping[Any, float] | None) -> dict[str, float]:
        return {CONTROL_NAMES[tid]: v for tid, v in (parse_bias(bias) or {}).items()}

    config = {
        "version": BUNDLE_VERSION,
        "feature_mode": feature_mode,
        "embedding_dim": dim,
        "listening_bias": by_name(listening_bias),
        "playing_bias": by_name(playing_bias),
        "logit_ema_alpha_listening": float(logit_ema_alpha_listening),
        "logit_ema_alpha_playing": float(logit_ema_alpha_playing),
        "hysteresis": {k: int(v) for k, v in (hysteresis or {}).items()},
        "heads": heads,
    }
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / WEIGHTS_FILE, **arrays)
    (dst / CONFIG_FILE).write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


def max_logit_diff(members_pt: str | Path, bundle_dir: str | Path, ticks: int = 32, seed: int = 0) -> dict[str, float]:
    """Max |PyTorch - NumPy streaming| ensemble log-probability per head on random frame states."""
    import torch

    members = torch.load(members_pt, map_location="cpu", weights_only=True)
    probe = OptionCProbe(bundle_dir)
    rng = np.random.default_rng(seed)
    out: dict[str, float] = {}
    for name, source in ((LISTENING, "listen"), (PLAYING, "play")):
        head = probe._heads[name]
        frames = (3.0 * rng.standard_normal((ticks, 6, probe.embedding_dim))).astype(np.float32)
        head.reset()
        feats = torch.from_numpy(np.stack([head._features(f) for f in frames]))
        head.reset()
        got = np.stack([head.step(f) for f in frames])
        with torch.no_grad():
            want = sum(
                torch.log_softmax(_torch_reference_logits(spec, m["state"], feats), dim=-1)
                for spec, m in zip(probe.config["heads"][name]["members"], members[source])
            ) / len(members[source])
        out[name] = float(np.abs(got - want.numpy()).max())
    return out


def export_v2_candidate_to_bundle(src_dir: str | Path, dst_dir: str | Path, tol: float = 1e-4) -> dict[str, Any]:
    """Export a v2 candidate (`members.pt` + `calibration.json`) and check it against PyTorch."""
    src = Path(src_dir)
    calibration = json.loads((src / "calibration.json").read_text(encoding="utf-8"))["calibration"]
    listen, play = calibration["listen"], calibration["play"]
    dst = export_torch_probe_to_npz(
        src / "members.pt",
        dst_dir,
        listening_bias={ACT_IDLE: listen["bias"][0], ACT_LISTEN: listen["bias"][1], ACT_SPEAK: listen["bias"][2]},
        playing_bias={ACT_IDLE: play["bias"][0], ACT_LISTEN: play["bias"][1], ACT_YIELD: play["bias"][2]},
        logit_ema_alpha_listening=listen["alpha"],
        logit_ema_alpha_playing=play["alpha"],
        hysteresis={
            "onset_confirm_ticks": listen["onset_confirm"],
            "speak_confirm_ticks": listen["speak_confirm"],
            "yield_confirm_ticks": play["yield_confirm"],
        },
    )
    diffs = max_logit_diff(src / "members.pt", dst)
    if max(diffs.values()) >= tol:
        raise RuntimeError(f"NumPy probe differs from PyTorch by {diffs} (tolerance {tol})")
    return {"bundle_dir": str(dst), "max_abs_logit_diff": diffs}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export a v2 PyTorch probe candidate to a NumPy bundle")
    p.add_argument("src_dir", type=Path)
    p.add_argument("dst_dir", type=Path)
    args = p.parse_args(argv)
    print(json.dumps(export_v2_candidate_to_bundle(args.src_dir, args.dst_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
