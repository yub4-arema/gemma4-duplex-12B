"""Clean-room Gate 0-3 evaluation suite for Gemma 4 12B full-duplex (`v09`).

Implements `v09/docs/03-training-and-gates.md` §3:
- `--mode gate0`: Tokenizer bijection, causal consistency, P0-1/forbidden mask, 240ms probe latency, VRAM.
- `--mode gate1`: Common Voice JA 61-item CER + Tofulive (>=20) tag/skip/leak evaluation.
- `--mode gate2`: `val.jsonl` decision_bias grid search + `eval.jsonl` 240ms streaming replay & Gate 2.5 metrics.
- `--mode gate3-compare`: Side-by-side Markdown comparison of `Q4_0` vs `Q4_K_M` Gate 0/1/2 reports.

`--probe-dir <bundle>` switches Gates 0-2 to Option C (stock GGUF, hidden-state probe): no control
token may reach the KV, calibration is the bundle's frozen one, and audio is replayed through the
public `DuplexSession` API. Without it the control-token evaluation is unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# Frozen assets: read-only. Nothing in v091 writes below this directory (`tests/test_v09_frozen.py`).
V09_ROOT = REPO_ROOT / "v09"
V091_ROOT = REPO_ROOT / "v091"
V09_SRC = V091_ROOT / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine  # noqa: E402
from tofu_duplex.probe import LISTENING, PLAYING, OptionCProbe  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    CONTROL_NAMES,
    EVT_LISTENING,
    EVT_PLAYING,
    FORBIDDEN_PLACEHOLDER_CHARS,
    PLAYING_ALLOWED,
    STEP_FRAMES,
    TURN_END,
    USER_TURN_ALLOWED,
    HistoryTurn,
    PromptBuilder,
    build_forbidden_gen_ids,
    pick_decision,
    sample_next_token,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

DEFAULT_MODEL = Path(r"C:\Users\tsuch\models\gemma-4-12b-it-qat-q4_0.gguf")
DEFAULT_MMPROJ = Path(r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf")
DEFAULT_CV_EVAL = REPO_ROOT / "v08" / "data" / "common_voice_ja" / "common_voice_ja_eval.jsonl"
DEFAULT_VAL_JSONL = V09_ROOT / "data" / "duplex_v1" / "val.jsonl"
DEFAULT_EVAL_JSONL = V09_ROOT / "data" / "duplex_v1" / "eval.jsonl"
SPEECH_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp" / "current" / "speech.exe"
TOFU_VOICE_PRIMARY = Path(r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.voice.gguf")
TOFU_VOICE_FALLBACK = REPO_ROOT / "v08_1" / "work" / "voices" / "ai_tofu_v5.voice.gguf"
SAMPLE_WAV = V09_ROOT / "work" / "audio_check_pack" / "wavs_f32" / "01_speak_synth" / "spk_s_00.wav"

CV_TRANSCRIBE_SYSTEM_PROMPT = (
    "あなたは正確な日本語音声文字起こし器です。"
    "聞こえた日本語の発話内容だけを、余計な説明や記号を付けずにそのまま文字起こししてください。"
)

_NORM_JA_RE = re.compile(r"[\s\u3000、。,.・…「」『』（）()\[\]！？!?\"'’]+")
_MOTION_TAG_RE = re.compile(r"\[motion:[a-zA-Z0-9_]+\]")
_VOICE_TAG_RE = re.compile(r"\[(?!(?:motion:|skip\]))[^\]\n]{2,40}\]|<(?:slow|emphasis)>")
_UNUSED_LEAK_RE = re.compile(r"<unused\d+>")

DECISION_CLASSES: tuple[int, ...] = (ACT_SPEAK, ACT_LISTEN, ACT_IDLE, ACT_YIELD)
CONTROL_TOKEN_IDS: frozenset[int] = frozenset(CONTROL_NAMES)

# Option C pass criteria that `docs/03` §3 states as absolute numbers.
STOCK_BASE_CV_CER = 0.2292
CV_EVAL_ITEMS = 61
MIN_TOFULIVE_SAMPLES = 20
OFFICIAL_AMBIENT_SECONDS = 300.0
PROBE_TICK_BUDGET_MS = 45.0


# ---------------------------------------------------------------------------
# Shared text / metric helpers (pure Python + NumPy, unit-testable)
# ---------------------------------------------------------------------------


def normalize_ja_text(text: str) -> str:
    """Strip whitespace and punctuation while preserving Japanese characters (including `ー`)."""
    return _NORM_JA_RE.sub("", text or "").strip()


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, Any]:
    """Compute corpus-level normalized Japanese CER and per-sample edit stats."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) length mismatch")
    total_edits = 0
    total_chars = 0
    per_sample: list[dict[str, Any]] = []
    for ref, hyp in zip(refs, hyps):
        nref = normalize_ja_text(ref)
        nhyp = normalize_ja_text(hyp)
        edits = levenshtein_distance(nref, nhyp)
        rlen = len(nref)
        total_edits += edits
        total_chars += rlen
        per_sample.append(
            {
                "ref": ref,
                "hyp": hyp,
                "norm_ref": nref,
                "norm_hyp": nhyp,
                "edits": edits,
                "ref_len": rlen,
                "cer": round(edits / max(1, rlen), 6),
            }
        )
    cer = total_edits / max(1, total_chars)
    return {
        "n_samples": len(refs),
        "total_edits": total_edits,
        "total_ref_chars": total_chars,
        "cer": round(cer, 6),
        "per_sample": per_sample,
    }


def check_tofulive_output(
    text: str,
    token_ids: Sequence[int],
    forbidden_set: set[int],
    is_skip_target: bool,
) -> dict[str, Any]:
    """Inspect a single Tofulive response for control leaks, tags, and `[skip]` behavior."""
    leaked_ids = [int(tid) for tid in token_ids if int(tid) in forbidden_set]
    leaked_chars = [ch for ch in FORBIDDEN_PLACEHOLDER_CHARS if ch in text]
    leaked_unused = _UNUSED_LEAK_RE.findall(text)
    has_motion = bool(_MOTION_TAG_RE.search(text))
    has_voice_tag = bool(_VOICE_TAG_RE.search(text))
    pred_skip = text.strip().startswith("[skip]")
    return {
        "leaked_ids": leaked_ids,
        "leaked_chars": leaked_chars,
        "leaked_unused": leaked_unused,
        "leak_count": len(leaked_ids) + len(leaked_chars) + len(leaked_unused),
        "has_motion_tag": has_motion,
        "has_voice_tag": has_voice_tag,
        "is_skip_target": bool(is_skip_target),
        "pred_skip": pred_skip,
        "skip_correct": (pred_skip == bool(is_skip_target)),
    }


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] = DECISION_CLASSES,
) -> dict[str, Any]:
    """Compute per-class Precision/Recall/F1 and macro F1 over decision IDs."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred length mismatch")
    per_class: dict[str, dict[str, Any]] = {}
    f1_vals: list[float] = []
    for lbl in labels:
        name = CONTROL_NAMES.get(int(lbl), str(lbl))
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "id": int(lbl),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1_vals.append(f1)
    macro_f1 = sum(f1_vals) / max(1, len(f1_vals))
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    return {
        "n_samples": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def grid_search_decision_bias(
    records: Sequence[dict[str, Any]],
    bias_grid: Sequence[float] = (-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
) -> dict[str, Any]:
    """Grid-search `(ACT_SPEAK, ACT_IDLE, ACT_YIELD)` logit biases against `ACT_LISTEN=0.0`."""
    if not records:
        raise ValueError("Cannot grid-search decision_bias on empty validation records")

    # Pre-extract compact arrays for fast vectorized search.
    evt_arr = np.asarray([int(r["evt_id"]) for r in records], dtype=np.int32)
    true_arr = np.asarray([int(r["action_id"]) for r in records], dtype=np.int32)
    l_speak = np.asarray([float(r["logits"][ACT_SPEAK]) for r in records], dtype=np.float32)
    l_listen = np.asarray([float(r["logits"][ACT_LISTEN]) for r in records], dtype=np.float32)
    l_idle = np.asarray([float(r["logits"][ACT_IDLE]) for r in records], dtype=np.float32)
    l_yield = np.asarray([float(r["logits"][ACT_YIELD]) for r in records], dtype=np.float32)

    is_listening = evt_arr == EVT_LISTENING
    is_playing = evt_arr == EVT_PLAYING

    best_score = -1e9
    best_bias = {ACT_SPEAK: 0.0, ACT_LISTEN: 0.0, ACT_IDLE: 0.0, ACT_YIELD: 0.0}
    best_metrics: dict[str, Any] = {}

    for b_speak in bias_grid:
        for b_idle in bias_grid:
            for b_yield in bias_grid:
                s_speak = l_speak + b_speak
                s_idle = l_idle + b_idle
                s_yield = l_yield + b_yield

                # EVT_LISTENING -> {ACT_SPEAK, ACT_LISTEN, ACT_IDLE}
                pred_l = np.where(
                    (s_speak >= l_listen) & (s_speak >= s_idle),
                    ACT_SPEAK,
                    np.where(s_idle > l_listen, ACT_IDLE, ACT_LISTEN),
                )
                # EVT_PLAYING -> {ACT_LISTEN, ACT_YIELD, ACT_IDLE}
                pred_p = np.where(
                    (s_yield >= l_listen) & (s_yield >= s_idle),
                    ACT_YIELD,
                    np.where(s_idle > l_listen, ACT_IDLE, ACT_LISTEN),
                )
                pred = np.where(is_listening, pred_l, np.where(is_playing, pred_p, ACT_LISTEN))

                f1_sum = 0.0
                n_cls = 0
                for lbl in DECISION_CLASSES:
                    t_mask = true_arr == lbl
                    sup = int(np.sum(t_mask))
                    if sup == 0:
                        continue
                    p_mask = pred == lbl
                    tp = int(np.sum(t_mask & p_mask))
                    fp = int(np.sum((~t_mask) & p_mask))
                    fn = sup - tp
                    denom = 2 * tp + fp + fn
                    f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
                    n_cls += 1
                macro_f1 = f1_sum / max(1, n_cls)

                # Penalize false-fire: IDLE/LISTEN->SPEAK or PLAY_LISTEN/IDLE->YIELD.
                ff_mask = (is_listening & (true_arr != ACT_SPEAK) & (pred == ACT_SPEAK)) | (
                    is_playing & (true_arr != ACT_YIELD) & (pred == ACT_YIELD)
                )
                n_non_fire = int(np.sum((is_listening & (true_arr != ACT_SPEAK)) | (is_playing & (true_arr != ACT_YIELD))))
                ff_rate = int(np.sum(ff_mask)) / max(1, n_non_fire)

                l2_pen = 1e-4 * (b_speak * b_speak + b_idle * b_idle + b_yield * b_yield)
                score = macro_f1 - 0.5 * max(0.0, ff_rate - 0.08) - l2_pen
                if score > best_score:
                    best_score = score
                    best_bias = {
                        ACT_SPEAK: float(b_speak),
                        ACT_LISTEN: 0.0,
                        ACT_IDLE: float(b_idle),
                        ACT_YIELD: float(b_yield),
                    }
                    best_metrics = compute_classification_metrics(true_arr.tolist(), pred.tolist())
                    best_metrics["false_fire_rate"] = round(ff_rate, 4)

    return {
        "decision_bias": {str(k): v for k, v in best_bias.items()},
        "decision_bias_named": {CONTROL_NAMES[k]: v for k, v in best_bias.items()},
        "objective_score": round(float(best_score), 6),
        "val_metrics": best_metrics,
    }


# ---------------------------------------------------------------------------
# Engine / audio helpers
# ---------------------------------------------------------------------------


def _query_nvidia_smi() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            encoding="utf-8",
        ).strip().splitlines()[0]
        used, total, free = [int(x.strip()) for x in out.split(",")]
        return {"used_mib": used, "total_mib": total, "free_mib": free}
    except Exception:
        return None


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _load_pcm_16k_floored(wav_path: Path, seed: int = 7) -> np.ndarray:
    wav = dsp.read_wav_16k(wav_path)
    return dsp.ensure_comfort_floor(wav, np.random.default_rng(seed))


def _pad_to_frame(pcm: np.ndarray) -> np.ndarray:
    rem = pcm.size % AUDIO_FRAME_SAMPLES
    if rem == 0:
        return pcm
    return np.concatenate([pcm, np.zeros(AUDIO_FRAME_SAMPLES - rem, dtype=np.float32)])


class _KvAudit:
    """Count what reaches the KV as text: Option C allows neither control tokens nor literal PAD."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.control_token_decodes = 0
        self.literal_pad_decodes = 0

    def __enter__(self) -> "_KvAudit":
        original = self.engine.decode_tokens

        def counting(tokens: Sequence[int], compute_last_logits: bool = False) -> int:
            self.control_token_decodes += sum(1 for t in tokens if int(t) in CONTROL_TOKEN_IDS)
            self.literal_pad_decodes += sum(1 for t in tokens if int(t) == AUDIO_PAD_ID)
            return original(tokens, compute_last_logits=compute_last_logits)

        self.original = original
        self.engine.decode_tokens = counting
        return self

    def __exit__(self, *exc: Any) -> None:
        self.engine.decode_tokens = self.original

    @property
    def clean(self) -> bool:
        return self.control_token_decodes == 0 and self.literal_pad_decodes == 0

    def summary(self) -> dict[str, Any]:
        return {
            "control_token_decodes": self.control_token_decodes,
            "literal_pad_decodes": self.literal_pad_decodes,
            "pass": self.clean,
        }


def _load_probe(args: argparse.Namespace) -> OptionCProbe | None:
    return OptionCProbe(args.probe_dir) if args.probe_dir else None


def _probe_session_config(probe: OptionCProbe) -> SessionConfig:
    """The runtime's own configuration for this bundle: calibration frozen at export, from `val`."""
    return SessionConfig(**probe.session_config_overrides())


def _probe_bundle_info(probe: OptionCProbe) -> dict[str, Any]:
    cfg = _probe_session_config(probe)

    def named(bias: dict[int, float] | None) -> dict[str, float]:
        return {CONTROL_NAMES[k]: v for k, v in (bias or {}).items()}

    return {
        "dir": str(probe.bundle_dir),
        "version": probe.version,
        "feature_mode": probe.feature_mode,
        "embedding_dim": probe.embedding_dim,
        "members": {name: [m["arch"] for m in head["members"]] for name, head in probe.config["heads"].items()},
        "listening_bias": named(cfg.listening_bias),
        "playing_bias": named(cfg.playing_bias),
        "logit_ema_alpha_listening": cfg.logit_ema_alpha_listening,
        "logit_ema_alpha_playing": cfg.logit_ema_alpha_playing,
        "speech_onset_confirm_ticks": cfg.speech_onset_confirm_ticks,
        "speak_confirm_ticks": cfg.speak_confirm_ticks,
        "yield_confirm_ticks": cfg.yield_confirm_ticks,
        "sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(probe.bundle_dir.iterdir())
            if f.is_file()
        },
    }


def _option_c_engine_config(args: argparse.Namespace) -> EngineConfig:
    """Stock GGUF: there is no control token to patch or verify."""
    return EngineConfig(
        model_path=str(args.model),
        mmproj_path=str(args.mmproj),
        n_ctx=8192,
        kv_q8_0=True,
        swa_full=True,
        require_patched_tokens=False,
        verify_control_tokens=False,
    )


def _decode_prefix_with_audio(
    engine: Gemma4AudioEngine,
    pb: PromptBuilder,
    system_text: str,
    history: Sequence[dict[str, Any]],
    v09_root: Path,
) -> None:
    """Decode `[BOS] + system + history`, encoding any audio-only history turns via `mtmd`."""
    from tofu_duplex.protocol import BOS_ID, CHANNEL_END, CHANNEL_START, TURN_END, TURN_START

    has_audio_hist = any(h.get("user_text") is None and h.get("user_audio_path") for h in history)
    if not has_audio_hist:
        turns = [
            HistoryTurn(
                user_text=h.get("user_text"),
                user_audio_n_tokens=h.get("user_audio_n_tokens"),
                user_audio_path=h.get("user_audio_path"),
                ai_text=h.get("ai_text") or "",
                evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
                ai_action_id=int(h["ai_action_id"]) if h.get("ai_action_id") is not None else None,
            )
            for h in history
        ]
        engine.decode_tokens(pb.build_prefix_ids(system_text, turns), compute_last_logits=False)
        return

    engine.decode_tokens(
        [BOS_ID, TURN_START, *pb.system_nl_ids, *pb.tokenize_plain(system_text), TURN_END, *pb.nl_ids],
        compute_last_logits=False,
    )
    for h in history:
        if h.get("user_text") is not None:
            engine.decode_tokens(
                [TURN_START, *pb.user_nl_ids, *pb.tokenize_plain(str(h["user_text"])), TURN_END, *pb.nl_ids],
                compute_last_logits=False,
            )
        else:
            evt = int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING
            wav_path = v09_root / str(h["user_audio_path"])
            pcm = _load_pcm_16k_floored(wav_path)
            engine.open_audio_span(pb.build_audio_turn_open_ids(evt))
            engine.push_audio_pcm(pcm, flush_pad=True)
            engine.close_audio_span(
                [258883, TURN_END, *pb.nl_ids],  # EOA_ID + TURN_END + \n
                compute_last_logits=False,
            )
        ai_toks = [TURN_START, *pb.model_nl_ids]
        if h.get("ai_action_id") is not None and not pb.native:
            ai_toks.extend([CHANNEL_START, *pb.thought_nl_ids, CHANNEL_END, int(h["ai_action_id"])])
        ai_toks.extend(pb.tokenize_plain(h.get("ai_text") or ""))
        ai_toks.extend([TURN_END, *pb.nl_ids])
        engine.decode_tokens(ai_toks, compute_last_logits=False)


def _history_turns(history: Sequence[dict[str, Any]]) -> list[HistoryTurn]:
    return [
        HistoryTurn(
            user_text=h.get("user_text"),
            user_audio_n_tokens=h.get("user_audio_n_tokens"),
            user_audio_path=h.get("user_audio_path"),
            ai_text=h.get("ai_text") or "",
            evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
            ai_action_id=int(h["ai_action_id"]) if h.get("ai_action_id") is not None else None,
        )
        for h in history
    ]


def _step_chunks(pcm: np.ndarray) -> list[np.ndarray]:
    """Cut a clip into zero-padded 240 ms probe chunks."""
    step = STEP_FRAMES * AUDIO_FRAME_SAMPLES
    n_chunks = max(1, (pcm.size + step - 1) // step)
    padded = np.zeros(n_chunks * step, dtype=np.float32)
    padded[: pcm.size] = pcm
    return [padded[i * step : (i + 1) * step] for i in range(n_chunks)]


def _commit_user_turn(sess: DuplexSession, pcm: np.ndarray) -> int:
    """Speak one utterance into the session and confirm its end; return its audio frame count."""
    confirm = max(1, int(sess.cfg.speak_confirm_ticks))
    pcm = _pad_to_frame(pcm)
    if pcm.size < confirm * AUDIO_FRAME_SAMPLES:
        raise ValueError(f"utterance of {pcm.size} samples is shorter than {confirm} confirm ticks")
    cut_at = pcm.size - (confirm - 1) * AUDIO_FRAME_SAMPLES
    for chunk in (pcm[:cut_at], *pcm[cut_at:].reshape(-1, AUDIO_FRAME_SAMPLES)):
        res = sess.step_audio(chunk, force_decision=ACT_SPEAK)
    if res is None or res.decision != ACT_SPEAK:
        raise RuntimeError("forced end-of-turn was not confirmed by the session")
    return res.audio_tokens_in_turn


def _prime_session(
    engine: Any,
    system_text: str,
    history: Sequence[dict[str, Any]],
    v09_root: Path,
    playing: bool,
    cfg: SessionConfig,
    seed: int,
    probe: OptionCProbe | None = None,
) -> DuplexSession:
    """Bring a new session to the start of the evaluated clip through its public API only.

    Turns from the first audio turn onwards are spoken and committed with `enter_playing`, so the
    KV layout is the runtime one. `playing=True` leaves the last turn's playback open.
    """
    turns = _history_turns(history)
    if playing and not turns:
        sess = DuplexSession(engine=engine, system_text=system_text, cfg=cfg, seed=seed, probe=probe)
        sess.start(playing=True)
        return sess
    live_from = next((i for i, t in enumerate(turns) if t.user_text is None), len(turns))
    if playing:
        live_from = min(live_from, len(turns) - 1)
    sess = DuplexSession(
        engine=engine, system_text=system_text, history=turns[:live_from], cfg=cfg, seed=seed, probe=probe
    )
    sess.start()
    rng = np.random.default_rng(seed)
    for i in range(live_from, len(turns)):
        turn = turns[i]
        if turn.user_text is None:
            if not turn.user_audio_path:
                raise ValueError("audio history turn has no user_audio_path")
            pcm = _load_pcm_16k_floored(v09_root / turn.user_audio_path, seed=seed + i)
        else:
            # A text turn only needs a closed span; `enter_playing` replaces this audio with the text.
            silence = np.zeros(max(1, cfg.speak_confirm_ticks) * AUDIO_FRAME_SAMPLES, dtype=np.float32)
            pcm = dsp.ensure_comfort_floor(silence, rng)
        n_frames = _commit_user_turn(sess, pcm)
        sess.enter_playing(turn.user_text, n_frames if turn.user_text is None else None, turn.ai_text)
        if not (playing and i == len(turns) - 1):
            sess.transition_playing_to_listening(spoken_prefix=turn.ai_text, triggered_by_yield=False)
    return sess


def check_multi_turn_audio_history(
    engine: Any,
    user_pcms: Sequence[np.ndarray],
    system_text: str = "",
    cfg: SessionConfig | None = None,
    probe: OptionCProbe | None = None,
) -> dict[str, Any]:
    """Hold several spoken turns in one session; earlier audio must stay in the KV as embeddings."""
    if len(user_pcms) < 2:
        return {"pass": False, "reason": "needs at least two audio clips"}
    literal_pads = 0
    original_decode = engine.decode_tokens

    def _counting_decode(tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        nonlocal literal_pads, control_tokens
        literal_pads += sum(1 for t in tokens if int(t) == AUDIO_PAD_ID)
        control_tokens += sum(1 for t in tokens if int(t) in CONTROL_TOKEN_IDS)
        return original_decode(tokens, compute_last_logits=compute_last_logits)

    reply = "はい、わかりました。"
    control_tokens = 0
    expected: list[int] = []
    held: list[int] = []
    engine.decode_tokens = _counting_decode
    try:
        if cfg is None and probe is not None:
            cfg = _probe_session_config(probe)
        sess = DuplexSession(engine=engine, system_text=system_text, cfg=cfg or SessionConfig(), probe=probe)
        sess.start()
        for i, pcm in enumerate(user_pcms):
            n_frames = _commit_user_turn(sess, pcm)
            sess.enter_playing(None, n_frames, reply)
            # Truncate the last reply so that the history is resynced, not just reused.
            heard = reply if i < len(user_pcms) - 1 else reply[:2]
            sess.transition_playing_to_listening(spoken_prefix=heard, triggered_by_yield=False)
            expected.append((expected[-1] if expected else 0) + n_frames)
            held.append(sess.trace_tokens().count(AUDIO_PAD_ID))
    finally:
        engine.decode_tokens = original_decode
    native = {} if probe is None else {"control_token_decodes": control_tokens}
    return {
        **native,
        "pass": literal_pads == 0 and held == expected and (probe is None or control_tokens == 0),
        "turns": len(user_pcms),
        "literal_pad_decodes": literal_pads,
        "audio_positions_expected": expected,
        "audio_positions_in_kv": held,
    }


def _greedy_or_sample_generate(
    engine: Gemma4AudioEngine,
    forbidden_ids: np.ndarray,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repeat_penalty: float = 1.0,
    seed: int = 42,
) -> tuple[str, list[int]]:
    gen_ids: list[int] = []
    rng = np.random.default_rng(seed)
    for _ in range(max_tokens):
        tok = sample_next_token(
            engine.get_last_logits(),
            forbidden_ids=forbidden_ids,
            temperature=temperature,
            top_p=top_p,
            recent_token_ids=gen_ids,
            repeat_penalty=repeat_penalty,
            rng=rng,
        )
        if tok == TURN_END or engine.is_eog(tok):
            break
        gen_ids.append(tok)
        engine.decode_tokens([tok], compute_last_logits=True)
    return engine.detokenize(gen_ids, special=False), gen_ids


# ---------------------------------------------------------------------------
# Gate 0
# ---------------------------------------------------------------------------


def _start_irodori_tts(port: int = 18091) -> tuple[subprocess.Popen[str], str]:
    import httpx

    voice_path = TOFU_VOICE_PRIMARY if TOFU_VOICE_PRIMARY.exists() else TOFU_VOICE_FALLBACK
    cmd = [str(SPEECH_EXE), "serve", "irodori-tts-v5", "--device", "gpu", "--port", str(port)]
    use_voice = False
    if voice_path.exists():
        cmd.extend(["--add-voice", f"tofu={voice_path}", "--voice", "tofu"])
        use_voice = True
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(180):
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"speech.exe exited early ({proc.returncode}): {err[:400]}")
        try:
            r = httpx.get(f"{base}/health", timeout=2.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Timed out waiting for speech.exe TTS server")

    model_id = httpx.get(f"{base}/v1/models", timeout=5.0).json()["data"][0]["id"]
    warm = httpx.post(
        f"{base}/v1/audio/speech",
        json={
            "model": model_id,
            "input": "こんにちは、テストです。",
            "voice": "tofu" if use_voice else "none",
            "response_format": "wav",
        },
        timeout=60.0,
    )
    if warm.status_code != 200:
        proc.kill()
        raise RuntimeError(f"TTS warmup failed ({warm.status_code}): {warm.text[:200]}")
    return proc, model_id


def _load_gate0_pcm(n_frames: int = 60) -> np.ndarray:
    need = n_frames * AUDIO_FRAME_SAMPLES
    if SAMPLE_WAV.exists():
        wav = dsp.read_wav_16k(SAMPLE_WAV)
        if wav.size >= need:
            return dsp.ensure_comfort_floor(wav[:need], np.random.default_rng(7))
    t = np.arange(need, dtype=np.float32) / dsp.SAMPLE_RATE
    synth = (0.12 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    return dsp.ensure_comfort_floor(synth, np.random.default_rng(7))


def _causal_cosine_threshold(model_path: str | Path) -> float:
    """`docs/03` §3: 0.998 for a 4-bit model, 0.999 otherwise (BF16, or a name that does not say)."""
    four_bit = re.search(r"(?i)(^|[-_.])i?q4([-_.]|$)", Path(model_path).name)
    return 0.998 if four_bit else 0.999


def _time_probe_steps(probe: OptionCProbe, n_steps: int = 200) -> dict[str, Any]:
    """Latency of the pure-NumPy head alone, on random `[6, D]` hidden states."""
    rng = np.random.default_rng(0)
    out: dict[str, Any] = {}
    finite = True
    for state in (LISTENING, PLAYING):
        probe.reset_state(state)
        ms: list[float] = []
        for _ in range(n_steps):
            emb = rng.standard_normal((STEP_FRAMES, probe.embedding_dim)).astype(np.float32)
            t0 = time.perf_counter()
            scores = probe.step(state, emb)
            ms.append((time.perf_counter() - t0) * 1000.0)
            finite = finite and all(np.isfinite(v) for v in scores.values())
        probe.reset_state(state)
        out[state] = {"median_ms": round(float(np.median(ms)), 3), "p99_ms": round(float(np.percentile(ms, 99)), 3)}
    out["finite"] = finite
    return out


def _latency_summary(ms: Sequence[float]) -> dict[str, Any]:
    return {
        "median_ms": round(float(np.median(ms)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
        "max_ms": round(float(max(ms)), 2),
    }


def _gate0_option_c_checks(eng: Any, probe: OptionCProbe, model_path: str | Path) -> dict[str, Any]:
    sys_txt = "あなたは丁寧で親しみやすい日本語の音声対話AIです。1〜2文で短く答えてください。"
    history = [HistoryTurn(user_text="今日の天気はどう？", ai_text="いい天気ですね！お出かけ日和です。")]
    cfg = replace(_probe_session_config(probe), speak_confirm_ticks=1, temperature=0.6, max_voice_tokens=32)
    pcm = _load_gate0_pcm(n_frames=60)
    step = STEP_FRAMES * AUDIO_FRAME_SAMPLES
    chunks = [pcm[i * step : (i + 1) * step] for i in range(10)]

    with _KvAudit(eng) as audit:
        sess = DuplexSession(eng, system_text=sys_txt, history=history, cfg=cfg, probe=probe, seed=42)

        # 1. Causal consistency: 240 ms ticks through the runtime vs the same frames in one batch.
        sess.start()
        for chunk in chunks[:-1]:
            sess.step_audio(chunk, force_decision=ACT_LISTEN)
        sess.step_audio(chunks[-1], force_decision=ACT_SPEAK)
        heard = sess.listening_pcm()
        logits_stream = np.array(eng.get_last_logits(), copy=True)

        # 2. Forbidden mask on the reply sampled from that sealed span.
        gen = sess.generate_reply()

        pb = PromptBuilder(eng.tokenize, native=True)
        eng.reset()
        eng.decode_tokens(pb.build_prefix_ids(sys_txt, history), compute_last_logits=False)
        eng.open_audio_span(pb.build_audio_turn_open_ids(EVT_LISTENING))
        eng.push_audio_pcm(heard)
        eng.close_audio_span(pb.build_probe_tail_ids(), compute_last_logits=True)
        logits_batch = eng.get_last_logits()

        # 3. 240 ms tick latency: a tick that keeps the span, and a silent tick that drops it.
        timings: dict[str, list[float]] = {}
        for name, decision in (("listening_tick", ACT_LISTEN), ("idle_drop_tick", ACT_IDLE)):
            sess.start()
            for tick in range(20):
                t0 = time.perf_counter()
                sess.step_audio(chunks[tick % 10], force_decision=decision)
                timings.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)

    top1_stream = int(np.argmax(logits_stream))
    top1_batch = int(np.argmax(logits_batch))
    cosine = _cosine_sim(logits_stream, logits_batch)
    threshold = _causal_cosine_threshold(model_path)
    forbidden_set = set(int(x) for x in build_forbidden_gen_ids(eng.tokenize, eng.vocab_size).tolist())
    leaked_ids = [tid for tid in gen.token_ids if tid in forbidden_set]
    leaked_chars = [ch for ch in FORBIDDEN_PLACEHOLDER_CHARS if ch in gen.text]
    latency: dict[str, Any] = {name: _latency_summary(ms) for name, ms in timings.items()}
    latency["median_ms"] = latency["listening_tick"]["median_ms"]
    latency["budget_ms"] = PROBE_TICK_BUDGET_MS
    latency["pass"] = all(latency[name]["median_ms"] < PROBE_TICK_BUDGET_MS for name in timings)
    step_latency = _time_probe_steps(probe)
    n_embd = int(getattr(eng, "n_embd_out", probe.embedding_dim))

    bundle_check = {
        "engine_n_embd_out": n_embd,
        "numpy_step": step_latency,
        "pass": n_embd == probe.embedding_dim and step_latency["finite"],
    }
    causal = {
        "top1_stream": top1_stream,
        "top1_batch": top1_batch,
        "cosine_sim": round(cosine, 6),
        "cosine_threshold": threshold,
        "max_abs_diff": round(float(np.max(np.abs(logits_stream - logits_batch))), 5),
        "pass": top1_stream == top1_batch and cosine >= threshold,
    }
    gen_check = {
        "n_tokens": len(gen.token_ids),
        "leaked_ids": leaked_ids,
        "leaked_chars": leaked_chars,
        "preview": gen.text[:120],
        "pass": not leaked_ids and not leaked_chars,
    }
    return {
        "bijection_check": "skipped (Option C uses the stock GGUF)",
        "probe_check": bundle_check,
        "causal_check": causal,
        "gen_check": gen_check,
        "probe_latency_240ms": latency,
        "kv_audit": audit.summary(),
        "gate0_pass": bool(
            bundle_check["pass"] and causal["pass"] and gen_check["pass"] and latency["pass"] and audit.clean
        ),
    }


def _run_gate0_option_c(args: argparse.Namespace, probe: OptionCProbe) -> dict[str, Any]:
    vram_baseline = _query_nvidia_smi()
    tts_proc = None
    tts_model = None
    eng = None
    try:
        if not args.no_tts:
            tts_proc, tts_model = _start_irodori_tts()
        vram_with_tts = _query_nvidia_smi() if not args.no_tts else None
        eng = Gemma4AudioEngine(_option_c_engine_config(args))
        vram_co_resident = _query_nvidia_smi()
        return {
            "mode": "gate0",
            "decision_mode": "option_c",
            "model": str(args.model),
            "mmproj": str(args.mmproj),
            "probe_bundle": _probe_bundle_info(probe),
            "tts_model": tts_model,
            "vram_baseline": vram_baseline,
            "vram_with_tts": vram_with_tts,
            "vram_co_resident": vram_co_resident,
            **_gate0_option_c_checks(eng, probe, args.model),
        }
    finally:
        if eng is not None:
            eng.close()
        if tts_proc is not None and tts_proc.poll() is None:
            tts_proc.terminate()
            try:
                tts_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tts_proc.kill()


def run_gate0(args: argparse.Namespace) -> dict[str, Any]:
    probe = _load_probe(args)
    if probe is not None:
        return _run_gate0_option_c(args, probe)
    vram_baseline = _query_nvidia_smi()
    tts_proc = None
    tts_model = None
    eng = None
    try:
        if not args.no_tts:
            tts_proc, tts_model = _start_irodori_tts()
        vram_with_tts = _query_nvidia_smi() if not args.no_tts else None

        cfg = EngineConfig(
            model_path=str(args.model),
            mmproj_path=str(args.mmproj),
            n_ctx=8192,
            kv_q8_0=True,
            swa_full=True,
            require_patched_tokens=args.require_patched,
        )
        eng = Gemma4AudioEngine(cfg)
        vram_co_resident = _query_nvidia_smi()

        pb = PromptBuilder(eng.tokenize)
        sys_txt = "あなたは丁寧で親しみやすい日本語の音声対話AIです。1〜2文で短く答えてください。"
        history = [HistoryTurn(user_text="今日の天気はどう？", ai_text="いい天気ですね！お出かけ日和です。")]
        prefix = pb.build_prefix_ids(sys_txt, history)
        open_ids = pb.build_audio_turn_open_ids(EVT_LISTENING)
        tail_ids = pb.build_probe_tail_ids()
        pcm = _load_gate0_pcm(n_frames=60)

        # 1. Causal consistency: streaming 6-frame ticks + probe + rollback vs one-shot batch
        eng.reset()
        eng.decode_tokens(prefix, compute_last_logits=False)
        eng.open_audio_span(open_ids)
        step = STEP_FRAMES * AUDIO_FRAME_SAMPLES
        for tick in range(10):
            eng.push_audio_pcm(pcm[tick * step : (tick + 1) * step])
            saved_n = eng.audio_span_tokens
            audio_pos = eng.checkpoint()
            eng.close_audio_span(tail_ids, compute_last_logits=True)
            if tick < 9:
                eng.rollback(audio_pos)
                eng.in_audio_span = True
                eng.audio_span_tokens = saved_n
        logits_stream = eng.get_last_logits()

        eng.reset()
        eng.decode_tokens(prefix, compute_last_logits=False)
        eng.open_audio_span(open_ids)
        eng.push_audio_pcm(pcm)
        eng.close_audio_span(tail_ids, compute_last_logits=True)
        logits_batch = eng.get_last_logits()

        top1_stream = int(np.argmax(logits_stream))
        top1_batch = int(np.argmax(logits_batch))
        cosine = _cosine_sim(logits_stream, logits_batch)
        max_diff = float(np.max(np.abs(logits_stream - logits_batch)))
        causal_pass = (top1_stream == top1_batch) and (cosine >= 0.999)

        # 2. P0-1 + Forbidden generation test
        forbidden = build_forbidden_gen_ids(eng.tokenize, eng.vocab_size)
        forbidden_set = set(int(x) for x in forbidden.tolist())
        eng.decode_tokens([ACT_SPEAK], compute_last_logits=True)
        gen_ids: list[int] = []
        rng = np.random.default_rng(42)
        for _ in range(32):
            tok = sample_next_token(
                eng.get_last_logits(),
                forbidden_ids=forbidden,
                temperature=0.6,
                top_p=0.9,
                recent_token_ids=gen_ids,
                rng=rng,
            )
            if tok == TURN_END or eng.is_eog(tok):
                break
            gen_ids.append(tok)
            eng.decode_tokens([tok], compute_last_logits=True)
        gen_text = eng.detokenize(gen_ids, special=False)
        leaked_ids = [tid for tid in gen_ids if tid in forbidden_set]
        leaked_chars = [ch for ch in FORBIDDEN_PLACEHOLDER_CHARS if ch in gen_text]
        gen_pass = (len(leaked_ids) == 0) and (len(leaked_chars) == 0)

        # 3. 20-tick 240ms probe + rollback latency benchmark
        eng.reset()
        eng.decode_tokens(prefix, compute_last_logits=False)
        eng.open_audio_span(open_ids)
        tick_ms: list[float] = []
        for tick in range(20):
            chunk = pcm[(tick % 10) * step : ((tick % 10) + 1) * step]
            t0 = time.perf_counter()
            eng.push_audio_pcm(chunk)
            saved_n = eng.audio_span_tokens
            audio_pos = eng.checkpoint()
            eng.close_audio_span(tail_ids, compute_last_logits=True)
            _ = eng.get_last_logits()
            eng.rollback(audio_pos)
            eng.in_audio_span = True
            eng.audio_span_tokens = saved_n
            tick_ms.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(tick_ms))
        p95_ms = float(np.percentile(tick_ms, 95))
        latency_pass = med_ms < 45.0

        return {
            "mode": "gate0",
            "model": str(args.model),
            "mmproj": str(args.mmproj),
            "require_patched": bool(args.require_patched),
            "tts_model": tts_model,
            "vram_baseline": vram_baseline,
            "vram_with_tts": vram_with_tts,
            "vram_co_resident": vram_co_resident,
            "tokenizer_status": eng.tokenizer_status,
            "causal_check": {
                "top1_stream": top1_stream,
                "top1_batch": top1_batch,
                "cosine_sim": round(cosine, 6),
                "max_abs_diff": round(max_diff, 5),
                "pass": causal_pass,
            },
            "gen_check": {
                "n_tokens": len(gen_ids),
                "leaked_ids": leaked_ids,
                "leaked_chars": leaked_chars,
                "preview": gen_text[:120],
                "pass": gen_pass,
            },
            "probe_latency_240ms": {
                "median_ms": round(med_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "min_ms": round(float(min(tick_ms)), 2),
                "max_ms": round(float(max(tick_ms)), 2),
                "all_ms": [round(x, 2) for x in tick_ms],
                "pass": latency_pass,
            },
            "gate0_pass": bool(causal_pass and gen_pass and latency_pass),
        }
    finally:
        if eng is not None:
            eng.close()
        if tts_proc is not None and tts_proc.poll() is None:
            tts_proc.terminate()
            try:
                tts_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tts_proc.kill()


# ---------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------


def _select_tofulive_samples(eval_jsonl: Path, max_samples: int) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tofu = [r for r in records if r.get("category") == "tofulive"]
    if max_samples <= 0 or len(tofu) <= max_samples:
        return tofu

    # Stratified pick across subtypes so text comments, Thinker, [skip], and audio SFT are all covered.
    by_sub: dict[str, list[dict[str, Any]]] = {}
    for r in tofu:
        by_sub.setdefault(str(r.get("subtype", "other")), []).append(r)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_samples:
        added = False
        for sub in sorted(by_sub.keys()):
            bucket = by_sub[sub]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= max_samples:
                    break
        if not added:
            break
        idx += 1
    return selected


def _load_cv_items(cv_eval_jsonl: Path, max_cv: int) -> list[dict[str, Any]]:
    """First `ACT_SPEAK` turn of every Common Voice JA eval session."""
    cv_records = [
        json.loads(line)
        for line in Path(cv_eval_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cv_items: list[dict[str, Any]] = []
    for rec in cv_records:
        for t in rec.get("turns") or []:
            if int(t.get("turn_index", -1)) == 0 and t.get("action") == "ACT_SPEAK":
                cv_items.append(
                    {
                        "session_id": rec.get("session_id"),
                        "ref": str(t["user_text"]),
                        "audio_path": REPO_ROOT / Path(str(t["audio_path"]).replace("\\", "/")),
                    }
                )
                break
    return cv_items[:max_cv] if max_cv > 0 else cv_items


def _transcribe_cv(
    eng: Any,
    pb: PromptBuilder,
    forbidden: np.ndarray,
    cv_items: Sequence[dict[str, Any]],
    duplex_mode: bool,
) -> dict[str, Any]:
    """Greedy transcription of every CV item; returns the CER report."""
    from tofu_duplex.protocol import TURN_START

    refs: list[str] = []
    hyps: list[str] = []
    cv_ids: list[str] = []
    for item in cv_items:
        pcm = _load_pcm_16k_floored(item["audio_path"], seed=7)
        eng.reset()
        prefix_ids = pb.build_prefix_ids(CV_TRANSCRIBE_SYSTEM_PROMPT, [])
        eng.decode_tokens(prefix_ids, compute_last_logits=False)
        if duplex_mode:
            open_ids = pb.build_audio_turn_open_ids(EVT_LISTENING)
        else:
            open_ids = [TURN_START, *pb.user_nl_ids, 256000]  # BOA_ID
        eng.open_audio_span(open_ids)
        eng.push_audio_pcm(pcm, flush_pad=True)
        eng.close_audio_span(pb.build_probe_tail_ids(), compute_last_logits=True)
        if duplex_mode:
            eng.decode_tokens([ACT_SPEAK], compute_last_logits=True)
        hyp, _ = _greedy_or_sample_generate(
            eng,
            forbidden_ids=forbidden,
            max_tokens=128,
            temperature=0.0,
            repeat_penalty=1.0,
        )
        refs.append(item["ref"])
        hyps.append(hyp)
        cv_ids.append(str(item["session_id"]))

    cer_report = compute_cer(refs, hyps)
    for sid, sample in zip(cv_ids, cer_report["per_sample"]):
        sample["session_id"] = sid
    return cer_report


def _tofulive_rows(
    eng: Any,
    pb: PromptBuilder,
    forbidden: np.ndarray,
    tofu_samples: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate one reply per Tofulive sample; a native `pb` puts no control token in the KV."""
    forbidden_set = set(int(x) for x in forbidden.tolist())
    tofu_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(tofu_samples):
        eng.reset()
        sys_text = rec.get("system_text") or ""
        _decode_prefix_with_audio(eng, pb, sys_text, rec.get("history") or [], V09_ROOT)
        if rec.get("audio_path") is not None and rec.get("evt_id") is not None:
            wav_path = V09_ROOT / str(rec["audio_path"])
            pcm = _load_pcm_16k_floored(wav_path, seed=100 + idx)
            eng.open_audio_span(pb.build_audio_turn_open_ids(int(rec["evt_id"])))
            eng.push_audio_pcm(pcm, flush_pad=True)
            eng.close_audio_span(pb.build_probe_tail_ids(), compute_last_logits=True)
            if not pb.native:
                eng.decode_tokens([ACT_SPEAK], compute_last_logits=True)
        else:
            open_ids = pb.build_text_turn_open_ids(str(rec.get("text_input") or ""))
            eng.decode_tokens(open_ids, compute_last_logits=True)

        gen_text, gen_ids = _greedy_or_sample_generate(
            eng,
            forbidden_ids=forbidden,
            max_tokens=128,
            temperature=0.0,
            repeat_penalty=1.05,
        )
        is_skip = str(rec.get("subtype", "")) == "tofu_text_skip" or str(
            rec.get("response_text", "")
        ).strip().startswith("[skip]")
        chk = check_tofulive_output(gen_text, gen_ids, forbidden_set, is_skip_target=is_skip)
        tofu_rows.append(
            {
                "id": rec.get("id"),
                "subtype": rec.get("subtype"),
                "is_audio": rec.get("audio_path") is not None,
                "response": gen_text,
                **chk,
            }
        )
    return tofu_rows


def _tofulive_summary(tofu_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_leaks = sum(r["leak_count"] for r in tofu_rows)
    non_skip_rows = [r for r in tofu_rows if not r["is_skip_target"]]
    skip_rows = [r for r in tofu_rows if r["is_skip_target"]]
    motion_rate = sum(1 for r in non_skip_rows if r["has_motion_tag"]) / max(1, len(non_skip_rows))
    voice_tag_rate = sum(1 for r in non_skip_rows if r["has_voice_tag"]) / max(1, len(non_skip_rows))
    skip_acc = sum(1 for r in skip_rows if r["skip_correct"]) / max(1, len(skip_rows))
    false_skip_rate = sum(1 for r in non_skip_rows if r["pred_skip"]) / max(1, len(non_skip_rows))
    return {
        "n_samples": len(tofu_rows),
        "n_skip_targets": len(skip_rows),
        "total_leaks": total_leaks,
        "motion_tag_rate": round(motion_rate, 4),
        "voice_tag_rate": round(voice_tag_rate, 4),
        "skip_accuracy": round(skip_acc, 4),
        "false_skip_rate": round(false_skip_rate, 4),
        "pass": total_leaks == 0,
        "samples": tofu_rows,
    }


def _listen_false_fire_rows(
    eng: Any,
    eval_records: Sequence[dict[str, Any]],
    v09_root: Path,
    probe: OptionCProbe,
    forbidden_set: set[int],
    max_listen: int = 0,
) -> tuple[int, list[dict[str, Any]]]:
    """Replay mid-speech `listen` clips and collect the replies the runtime would wrongly speak."""
    cfg = replace(_probe_session_config(probe), temperature=0.0, repeat_penalty=1.05)
    audio_recs = [r for r in eval_records if r.get("audio_path") is not None and r.get("evt_id") is not None]
    # The index among all audio records seeds the comfort noise, so this is the clip Gate 2 hears.
    listen = [
        (idx, r)
        for idx, r in enumerate(audio_recs)
        if str(r.get("category", "")) == "listen" and int(r["evt_id"]) == EVT_LISTENING
    ]
    if max_listen > 0:
        listen = listen[:max_listen]
    rows: list[dict[str, Any]] = []
    for idx, rec in listen:
        pcm = _pad_to_frame(_load_pcm_16k_floored(v09_root / str(rec["audio_path"]), seed=2000 + idx))
        sess = _prime_session(
            eng, rec.get("system_text") or "", rec.get("history") or [], v09_root, False, cfg, 3000 + idx, probe=probe
        )
        for chunk in _step_chunks(pcm):
            res = sess.step_audio(chunk, auto=True)
            if res is not None and res.decision == ACT_SPEAK:
                gen = sess.generate_reply()
                chk = check_tofulive_output(gen.text, gen.token_ids, forbidden_set, is_skip_target=False)
                rows.append({"id": rec.get("id"), "subtype": rec.get("subtype"), "response": gen.text, **chk})
                break
    return len(listen), rows


def _run_gate1_option_c(args: argparse.Namespace, probe: OptionCProbe) -> dict[str, Any]:
    if args.duplex_mode:
        raise ValueError("--duplex-mode decodes control tokens and cannot be combined with --probe-dir")
    cv_items = _load_cv_items(args.cv_eval_jsonl, args.max_cv)
    eval_records = [
        json.loads(line)
        for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    baseline_cer = STOCK_BASE_CV_CER
    baseline_source = "docs/03 §3 stock base"
    if args.baseline_json:
        base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        baseline_cer = float(base["common_voice_ja"]["cer"])
        baseline_source = str(args.baseline_json)

    with Gemma4AudioEngine(_option_c_engine_config(args)) as eng, _KvAudit(eng) as audit:
        pb = PromptBuilder(eng.tokenize, native=True)
        forbidden = build_forbidden_gen_ids(eng.tokenize, eng.vocab_size)
        cer_report = _transcribe_cv(eng, pb, forbidden, cv_items, duplex_mode=False)
        tofu_samples = _select_tofulive_samples(Path(args.eval_jsonl), args.max_tofulive)
        tofulive = _tofulive_summary(_tofulive_rows(eng, pb, forbidden, tofu_samples))
        n_listen, false_fires = _listen_false_fire_rows(
            eng,
            eval_records,
            V09_ROOT,
            probe,
            set(int(x) for x in forbidden.tolist()),
            max_listen=args.max_listen,
        )

    cer_delta_pt = round((cer_report["cer"] - baseline_cer) * 100.0, 4)
    cer_pass = cer_delta_pt <= 1.5
    fire_leaks = sum(r["leak_count"] for r in false_fires)
    tofulive["direct_leaks"] = tofulive["total_leaks"]
    tofulive["total_leaks"] += fire_leaks
    tofulive["pass"] = tofulive["total_leaks"] == 0
    tofulive["listen_false_fire"] = {
        "n_listen_clips": n_listen,
        "n_false_fires": len(false_fires),
        "leaks": fire_leaks,
        "samples": false_fires,
    }
    coverage = {
        "cv_items": cer_report["n_samples"],
        "tofulive_samples": tofulive["n_samples"],
        "listen_clips": n_listen,
        "pass": bool(
            cer_report["n_samples"] == CV_EVAL_ITEMS
            and tofulive["n_samples"] >= MIN_TOFULIVE_SAMPLES
            and n_listen > 0
            and args.max_listen <= 0
        ),
    }
    return {
        "mode": "gate1",
        "decision_mode": "option_c",
        "model": str(args.model),
        "mmproj": str(args.mmproj),
        "duplex_mode": False,
        "probe_bundle": _probe_bundle_info(probe),
        "prompt_spec": {
            "cv_system_prompt": CV_TRANSCRIBE_SYSTEM_PROMPT,
            "temperature": 0.0,
            "repeat_penalty": 1.0,
            "uses_evt_listening_and_act_speak": False,
        },
        "common_voice_ja": {
            **cer_report,
            "baseline_cer": baseline_cer,
            "baseline_source": baseline_source,
            "cer_delta_pt": cer_delta_pt,
            "pass": cer_pass,
        },
        "tofulive": tofulive,
        "kv_audit": audit.summary(),
        "coverage": coverage,
        "gate1_pass": bool(cer_pass and tofulive["pass"] and audit.clean and coverage["pass"]),
    }


def run_gate1(args: argparse.Namespace) -> dict[str, Any]:
    probe = _load_probe(args)
    if probe is not None:
        return _run_gate1_option_c(args, probe)

    cfg = EngineConfig(
        model_path=str(args.model),
        mmproj_path=str(args.mmproj),
        n_ctx=8192,
        kv_q8_0=True,
        swa_full=True,
        require_patched_tokens=args.require_patched,
    )
    with Gemma4AudioEngine(cfg) as eng:
        pb = PromptBuilder(eng.tokenize)
        forbidden = build_forbidden_gen_ids(eng.tokenize, eng.vocab_size)

        # 1. Common Voice JA eval (61 items, turn_index == 0, ACT_SPEAK)
        cv_items = _load_cv_items(args.cv_eval_jsonl, args.max_cv)
        cer_report = _transcribe_cv(eng, pb, forbidden, cv_items, duplex_mode=args.duplex_mode)

        cer_delta_pt = None
        cer_pass = True
        if args.baseline_json:
            base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
            base_cer = float(base["common_voice_ja"]["cer"])
            cer_delta_pt = round((cer_report["cer"] - base_cer) * 100.0, 4)
            cer_pass = cer_delta_pt <= 1.5

        # 2. Tofulive tag/comment/skip check (>= 20 samples)
        tofu_samples = _select_tofulive_samples(Path(args.eval_jsonl), args.max_tofulive)
        tofulive = _tofulive_summary(_tofulive_rows(eng, pb, forbidden, tofu_samples))

        return {
            "mode": "gate1",
            "model": str(args.model),
            "mmproj": str(args.mmproj),
            "duplex_mode": bool(args.duplex_mode),
            "prompt_spec": {
                "cv_system_prompt": CV_TRANSCRIBE_SYSTEM_PROMPT,
                "temperature": 0.0,
                "repeat_penalty": 1.0,
                "uses_evt_listening_and_act_speak": bool(args.duplex_mode),
            },
            "common_voice_ja": {
                **cer_report,
                "cer_delta_pt": cer_delta_pt,
                "pass": cer_pass,
            },
            "tofulive": tofulive,
            "gate1_pass": bool(cer_pass and tofulive["total_leaks"] == 0),
        }


# ---------------------------------------------------------------------------
# Gate 2 & 2.5
# ---------------------------------------------------------------------------


def _collect_val_decision_logits(
    engine: Gemma4AudioEngine,
    val_jsonl: Path,
    v09_root: Path,
    max_val: int = 0,
) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in val_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audio_recs = [r for r in records if r.get("audio_path") is not None and r.get("evt_id") is not None]
    if max_val > 0:
        audio_recs = audio_recs[:max_val]

    pb = PromptBuilder(engine.tokenize)
    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(audio_recs):
        engine.reset()
        _decode_prefix_with_audio(engine, pb, rec.get("system_text") or "", rec.get("history") or [], v09_root)
        pcm = _load_pcm_16k_floored(v09_root / str(rec["audio_path"]), seed=1000 + idx)
        engine.open_audio_span(pb.build_audio_turn_open_ids(int(rec["evt_id"])))
        engine.push_audio_pcm(pcm, flush_pad=True)
        engine.close_audio_span(pb.build_probe_tail_ids(), compute_last_logits=True)
        logits = engine.get_last_logits()
        out.append(
            {
                "id": rec.get("id"),
                "category": rec.get("category"),
                "subtype": rec.get("subtype"),
                "evt_id": int(rec["evt_id"]),
                "action_id": int(rec["action_id"]),
                "logits": {tid: float(logits[tid]) for tid in DECISION_CLASSES},
            }
        )
    return out


def evaluate_streaming_replay(
    engine: Any,
    eval_records: Sequence[dict[str, Any]],
    v09_root: Path,
    decision_bias: dict[int, float] | None = None,
    ambient_target_seconds: float = 300.0,
    speech_onset_confirm_ticks: int = 1,
    speak_confirm_ticks: int = 1,
    yield_confirm_ticks: int = 1,
    *,
    probe: OptionCProbe | None = None,
    ambient_pcm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run continuous 240ms streaming replay via `DuplexSession` and compute Gate 2 & 2.5 metrics.

    With `probe` the session runs Option C under the bundle's frozen calibration, so bias and
    confirm ticks may not be passed, and any control token or literal PAD decode fails the run.
    """
    if probe is None:
        if ambient_pcm is not None:
            raise ValueError("ambient_pcm is only supported with an Option C probe")
        cfg = SessionConfig(
            decision_bias=dict(decision_bias or {}),
            speech_onset_confirm_ticks=speech_onset_confirm_ticks,
            speak_confirm_ticks=speak_confirm_ticks,
            yield_confirm_ticks=yield_confirm_ticks,
        )
        return _replay_clips(engine, eval_records, v09_root, cfg, ambient_target_seconds, None, None)
    if decision_bias or (speech_onset_confirm_ticks, speak_confirm_ticks, yield_confirm_ticks) != (1, 1, 1):
        raise ValueError("Option C takes bias and confirm ticks from the probe bundle only")
    cfg = _probe_session_config(probe)
    with _KvAudit(engine) as audit:
        report = _replay_clips(engine, eval_records, v09_root, cfg, ambient_target_seconds, probe, ambient_pcm)
    report["decision_mode"] = "option_c"
    report["kv_audit"] = audit.summary()
    report["gate2_pass"] = bool(report["gate2_pass"] and audit.clean)
    return report


def _replay_clips(
    engine: Any,
    eval_records: Sequence[dict[str, Any]],
    v09_root: Path,
    cfg: SessionConfig,
    ambient_target_seconds: float,
    probe: OptionCProbe | None,
    ambient_pcm: np.ndarray | None,
) -> dict[str, Any]:
    speech_onset_confirm_ticks = cfg.speech_onset_confirm_ticks
    step_samples = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 samples = 240 ms
    audio_recs = [r for r in eval_records if r.get("audio_path") is not None and r.get("evt_id") is not None]

    y_true: list[int] = []
    y_pred: list[int] = []

    mid_listen_total = 0
    mid_listen_false_speak = 0
    speak_latencies_ms: list[float] = []
    yield_total = 0
    yield_recalled = 0
    yield_latencies_ms: list[float] = []
    play_listen_total = 0
    play_listen_passthrough = 0

    idle_clips: list[np.ndarray] = []
    per_sample: list[dict[str, Any]] = []

    for idx, rec in enumerate(audio_recs):
        evt_id = int(rec["evt_id"])
        true_act = int(rec["action_id"])
        subtype = str(rec.get("subtype", ""))
        category = str(rec.get("category", ""))
        meta = rec.get("meta") or {}

        pcm = _load_pcm_16k_floored(v09_root / str(rec["audio_path"]), seed=2000 + idx)
        pcm = _pad_to_frame(pcm)
        if category == "idle" and evt_id == EVT_LISTENING:
            idle_clips.append(pcm)

        history = rec.get("history") or []
        system_text = rec.get("system_text") or ""
        chunks = _step_chunks(pcm)
        sess = _prime_session(
            engine, system_text, history, v09_root, evt_id == EVT_PLAYING, cfg, 3000 + idx, probe=probe
        )
        ticks: list[int] = []
        for chunk in chunks:
            res = sess.step_audio(chunk, auto=True)
            if res is None:
                continue
            ticks.append(res.decision)
            if evt_id == EVT_LISTENING and res.decision == ACT_SPEAK:
                break
            if evt_id == EVT_PLAYING and res.decision == ACT_YIELD:
                break
        latched = (
            _playback_speech_confirmed(ticks, speech_onset_confirm_ticks)
            if evt_id == EVT_PLAYING
            else sess.speech_seen_in_span
        )

        pred_act = _confirmed_action(evt_id, ticks, latched)

        y_true.append(true_act)
        y_pred.append(pred_act)

        # Gate 2.5 metrics
        if category == "listen" and evt_id == EVT_LISTENING:
            mid_listen_total += 1
            if pred_act == ACT_SPEAK:
                mid_listen_false_speak += 1

        if true_act == ACT_SPEAK and evt_id == EVT_LISTENING and pred_act == ACT_SPEAK:
            fire_tick = ticks.index(ACT_SPEAK)
            fire_ms = (fire_tick + 1) * 240.0
            lead_in = float(meta.get("lead_in_ms") or 0.0)
            speech_dur = float(meta.get("speech_dur_ms") or 0.0)
            if speech_dur > 0.0:
                speech_end_ms = lead_in + speech_dur
            else:
                total_ms = float(meta.get("total_ms") or (pcm.size / 16.0))
                pause_ms = float(meta.get("measured_pause_ms") or 0.0)
                speech_end_ms = max(0.0, total_ms - pause_ms)
            speak_latencies_ms.append(max(0.0, fire_ms - speech_end_ms))

        if true_act == ACT_YIELD and evt_id == EVT_PLAYING:
            yield_total += 1
            if pred_act == ACT_YIELD:
                yield_recalled += 1
                fire_tick = ticks.index(ACT_YIELD)
                fire_ms = (fire_tick + 1) * 240.0
                lead_in = float(meta.get("lead_in_ms") or 0.0)
                yield_latencies_ms.append(max(0.0, fire_ms - lead_in))

        if category == "play_listen" and evt_id == EVT_PLAYING:
            play_listen_total += 1
            if pred_act != ACT_YIELD:
                play_listen_passthrough += 1

        per_sample.append(
            {
                "id": rec.get("id"),
                "category": category,
                "subtype": subtype,
                "evt_id": evt_id,
                "true_action": true_act,
                "pred_action": pred_act,
                "n_ticks": len(ticks),
            }
        )

    # 5-minute continuous silence/ambient false-fire stream
    ambient_false_fires = 0
    ambient_seconds = 0.0
    ambient_source = None
    ambient_unique_s = 0.0
    if (idle_clips or ambient_pcm is not None) and ambient_target_seconds > 0.0:
        sess = DuplexSession(
            engine=engine,
            system_text="環境音や無音には反応せず待機してください。",
            history=[],
            cfg=cfg,
            seed=9999,
            probe=probe,
        )
        sess.start()
        target_ticks = int(round(ambient_target_seconds / 0.24))
        if ambient_pcm is None:
            concat_idle = np.concatenate(idle_clips)
            ambient_source = f"{len(idle_clips)} idle clips, concatenated PCM"
        else:
            concat_idle = np.asarray(ambient_pcm, dtype=np.float32)
            ambient_source = "recording"
        ambient_unique_s = concat_idle.size / 16000.0
        if probe is not None:
            # One continuous stream that hears every sample, looping when the source is short.
            concat_idle = np.resize(concat_idle, target_ticks * step_samples)
        n_avail_ticks = max(1, concat_idle.size // step_samples)
        for t in range(target_ticks):
            c_idx = t % n_avail_ticks
            chunk = concat_idle[c_idx * step_samples : (c_idx + 1) * step_samples]
            res = sess.step_audio(chunk, auto=True)
            ambient_seconds += 0.24
            if res is not None and res.decision == ACT_SPEAK:
                ambient_false_fires += 1
                sess.start()

    cls_metrics = compute_classification_metrics(y_true, y_pred)
    mid_false_rate = mid_listen_false_speak / max(1, mid_listen_total)
    speak_lat_med = float(np.median(speak_latencies_ms)) if speak_latencies_ms else float("inf")
    ambient_rate_per_min = ambient_false_fires / max(1e-6, ambient_seconds / 60.0)
    yield_recall = yield_recalled / max(1, yield_total)
    yield_lat_med = float(np.median(yield_latencies_ms)) if yield_latencies_ms else float("inf")
    play_passthrough = play_listen_passthrough / max(1, play_listen_total)

    g25_checks = {
        "mid_speech_false_interrupt_rate": round(mid_false_rate, 4),
        "mid_speech_false_interrupt_pass": mid_false_rate <= 0.10,
        "speak_latency_median_ms": round(speak_lat_med, 2) if np.isfinite(speak_lat_med) else None,
        "speak_latency_pass": speak_lat_med <= 480.0,
        "ambient_duration_s": round(ambient_seconds, 2),
        "ambient_false_fires": ambient_false_fires,
        "ambient_false_fire_per_min": round(ambient_rate_per_min, 4),
        "ambient_false_fire_pass": ambient_rate_per_min <= 0.2,
        "yield_recall": round(yield_recall, 4),
        "yield_recall_pass": yield_recall >= 0.85,
        "yield_stop_latency_median_ms": round(yield_lat_med, 2) if np.isfinite(yield_lat_med) else None,
        "yield_stop_latency_pass": yield_lat_med <= 600.0,
        "playing_listen_passthrough_rate": round(play_passthrough, 4),
        "playing_listen_passthrough_pass": play_passthrough >= 0.85,
    }
    all_g25_pass = bool(
        g25_checks["mid_speech_false_interrupt_pass"]
        and g25_checks["speak_latency_pass"]
        and g25_checks["ambient_false_fire_pass"]
        and g25_checks["yield_recall_pass"]
        and g25_checks["yield_stop_latency_pass"]
        and g25_checks["playing_listen_passthrough_pass"]
    )

    native: dict[str, Any] = {}
    if probe is not None:
        native = {
            "ambient_source": ambient_source,
            "ambient_unique_s": round(ambient_unique_s, 2),
            "support": {
                "mid_speech_clips": mid_listen_total,
                "yield_clips": yield_total,
                "playing_listen_clips": play_listen_total,
                "speak_fires": len(speak_latencies_ms),
            },
        }
    return {
        "classification": cls_metrics,
        "gate2_5": g25_checks,
        "gate2_pass": all_g25_pass,
        "samples": per_sample,
        **native,
    }


def _collect_val_streaming_trajectories(
    engine: Any,
    val_jsonl: Path,
    v09_root: Path,
    max_val: int = 0,
    val_ambient_seconds: float = 60.0,
) -> tuple[list[dict[str, Any]], list[dict[int, float]]]:
    """Collect per-tick 240ms decision logits on `val.jsonl` ONLY (zero eval leakage)."""
    records = [
        json.loads(line)
        for line in val_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audio_recs = [r for r in records if r.get("audio_path") is not None and r.get("evt_id") is not None]
    if max_val > 0:
        audio_recs = audio_recs[:max_val]

    step_samples = STEP_FRAMES * AUDIO_FRAME_SAMPLES
    trajectories: list[dict[str, Any]] = []
    val_idle_clips: list[np.ndarray] = []

    for idx, rec in enumerate(audio_recs):
        evt_id = int(rec["evt_id"])
        true_act = int(rec["action_id"])
        category = str(rec.get("category", ""))
        meta = rec.get("meta") or {}

        pcm = _load_pcm_16k_floored(v09_root / str(rec["audio_path"]), seed=5000 + idx)
        pcm = _pad_to_frame(pcm)
        if category == "idle" and evt_id == EVT_LISTENING:
            val_idle_clips.append(pcm)

        history = rec.get("history") or []
        system_text = rec.get("system_text") or ""
        chunks = _step_chunks(pcm)
        tick_logits: list[dict[int, float]] = []
        sess = _prime_session(
            engine, system_text, history, v09_root, evt_id == EVT_PLAYING, SessionConfig(), 6000 + idx
        )
        for chunk in chunks:
            # Force ACT_LISTEN so every 240ms tick is probed without dropping or early-stopping.
            res = sess.step_audio(chunk, force_decision=ACT_LISTEN, auto=False)
            if res is not None:
                logits = engine.get_last_logits()
                tick_logits.append({tid: float(logits[tid]) for tid in DECISION_CLASSES})

        trajectories.append(
            {
                "id": rec.get("id"),
                "category": category,
                "subtype": str(rec.get("subtype", "")),
                "evt_id": evt_id,
                "action_id": true_act,
                "lead_in_ms": float(meta.get("lead_in_ms") or 0.0),
                "speech_dur_ms": float(meta.get("speech_dur_ms") or 0.0),
                "total_ms": float(meta.get("total_ms") or (pcm.size / 16.0)),
                "measured_pause_ms": float(meta.get("measured_pause_ms") or 0.0),
                "tick_logits": tick_logits,
            }
        )

    ambient_tick_logits: list[dict[int, float]] = []
    if val_idle_clips and val_ambient_seconds > 0.0:
        sess = DuplexSession(engine=engine, system_text="環境音や無音には反応せず待機してください。", history=[], seed=9998)
        sess.start()
        target_ticks = int(round(val_ambient_seconds / 0.24))
        concat_idle = np.concatenate(val_idle_clips)
        n_avail = max(1, concat_idle.size // step_samples)
        for t in range(target_ticks):
            c_idx = t % n_avail
            chunk = concat_idle[c_idx * step_samples : (c_idx + 1) * step_samples]
            res = sess.step_audio(chunk, force_decision=ACT_LISTEN, auto=False)
            if res is not None:
                logits = engine.get_last_logits()
                ambient_tick_logits.append({tid: float(logits[tid]) for tid in DECISION_CLASSES})

    return trajectories, ambient_tick_logits


def _run_streaming_fsm(
    raw_decisions: Iterable[int],
    evt_id: int,
    speech_onset_confirm_ticks: int,
    speak_confirm_ticks: int,
    yield_confirm_ticks: int,
    fallback_ticks: int = 10,
) -> tuple[list[int], bool]:
    """Apply `DuplexSession.step_audio` hysteresis to raw per-tick picks; stop at SPEAK / YIELD.

    Returns the per-tick decisions and whether the runtime would have confirmed user speech.
    """
    ticks: list[int] = []
    speech_seen = False
    post_idle = 0
    onset_streak = 0
    speak_streak = 0
    yield_streak = 0

    for best_id in raw_decisions:
        if evt_id == EVT_PLAYING:
            if best_id == ACT_YIELD:
                yield_streak += 1
                if yield_streak >= yield_confirm_ticks:
                    ticks.append(ACT_YIELD)
                    break
                ticks.append(ACT_LISTEN)
            else:
                yield_streak = 0
                ticks.append(best_id)
        else:
            if best_id == ACT_LISTEN:
                speak_streak = 0
                onset_streak += 1
                if onset_streak >= speech_onset_confirm_ticks:
                    speech_seen = True
                post_idle = 0
                ticks.append(ACT_LISTEN)
            elif best_id == ACT_IDLE:
                speak_streak = 0
                onset_streak = 0
                if not speech_seen:
                    ticks.append(ACT_IDLE)
                else:
                    post_idle += 1
                    if post_idle >= fallback_ticks:
                        ticks.append(ACT_SPEAK)
                        break
                    ticks.append(ACT_LISTEN)
            else:  # ACT_SPEAK
                onset_streak = 0
                speak_streak += 1
                if speak_streak >= speak_confirm_ticks:
                    ticks.append(ACT_SPEAK)
                    break
                post_idle = 0
                ticks.append(ACT_LISTEN)
    if evt_id == EVT_PLAYING:
        speech_seen = _playback_speech_confirmed(ticks, speech_onset_confirm_ticks)
    return ticks, speech_seen


def _playback_speech_confirmed(ticks: Sequence[int], speech_onset_confirm_ticks: int) -> bool:
    """The runtime confirms playback speech after consecutive non-IDLE ticks or a confirmed YIELD."""
    run = 0
    for tick in ticks:
        run = 0 if tick == ACT_IDLE else run + 1
        if tick == ACT_YIELD or run >= max(1, speech_onset_confirm_ticks):
            return True
    return False


def _confirmed_action(evt_id: int, ticks: Sequence[int], speech_latched: bool) -> int:
    """Score a clip by what the FSM committed to, not by any single tick.

    An unconfirmed onset blip is dropped by the next IDLE, so it counts as IDLE.
    """
    turn_change = ACT_YIELD if evt_id == EVT_PLAYING else ACT_SPEAK
    if turn_change in ticks:
        return turn_change
    return ACT_LISTEN if speech_latched else ACT_IDLE


def simulate_streaming_fsm_on_trajectories(
    trajectories: Sequence[dict[str, Any]],
    ambient_tick_logits: Sequence[dict[int, float]],
    decision_bias: dict[int, float],
    speech_onset_confirm_ticks: int = 1,
    speak_confirm_ticks: int = 1,
    yield_confirm_ticks: int = 1,
    fallback_ticks: int = 10,
) -> dict[str, Any]:
    """Offline exact simulation of `DuplexSession.step_audio` hysteresis over per-tick logits."""
    y_true: list[int] = []
    y_pred: list[int] = []
    mid_total = 0
    mid_false = 0
    speak_lats: list[float] = []
    yield_total = 0
    yield_rec = 0
    yield_lats: list[float] = []
    play_total = 0
    play_pass = 0

    for traj in trajectories:
        evt_id = int(traj["evt_id"])
        true_act = int(traj["action_id"])
        category = str(traj.get("category", ""))
        ticks, speech_latched = _run_streaming_fsm(
            (pick_decision(lg, PLAYING_ALLOWED if evt_id == EVT_PLAYING else USER_TURN_ALLOWED, decision_bias)
             for lg in traj["tick_logits"]),
            evt_id,
            speech_onset_confirm_ticks=speech_onset_confirm_ticks,
            speak_confirm_ticks=speak_confirm_ticks,
            yield_confirm_ticks=yield_confirm_ticks,
            fallback_ticks=fallback_ticks,
        )

        pred_act = _confirmed_action(evt_id, ticks, speech_latched)

        y_true.append(true_act)
        y_pred.append(pred_act)

        if category == "listen" and evt_id == EVT_LISTENING:
            mid_total += 1
            if pred_act == ACT_SPEAK:
                mid_false += 1
        if true_act == ACT_SPEAK and evt_id == EVT_LISTENING and pred_act == ACT_SPEAK:
            fire_ms = (ticks.index(ACT_SPEAK) + 1) * 240.0
            sdur = float(traj.get("speech_dur_ms") or 0.0)
            send_ms = (float(traj.get("lead_in_ms") or 0.0) + sdur) if sdur > 0.0 else max(0.0, float(traj.get("total_ms") or 0.0) - float(traj.get("measured_pause_ms") or 0.0))
            speak_lats.append(max(0.0, fire_ms - send_ms))
        if true_act == ACT_YIELD and evt_id == EVT_PLAYING:
            yield_total += 1
            if pred_act == ACT_YIELD:
                yield_rec += 1
                fire_ms = (ticks.index(ACT_YIELD) + 1) * 240.0
                yield_lats.append(max(0.0, fire_ms - float(traj.get("lead_in_ms") or 0.0)))
        if category == "play_listen" and evt_id == EVT_PLAYING:
            play_total += 1
            if pred_act != ACT_YIELD:
                play_pass += 1

    # Simulate ambient stream
    amb_fires = 0
    speech_seen = False
    post_idle = 0
    onset_streak = 0
    speak_streak = 0
    for lg in ambient_tick_logits:
        best_id = USER_TURN_ALLOWED[0]
        best_val = -float("inf")
        for tid in USER_TURN_ALLOWED:
            v = float(lg[tid]) + float(decision_bias.get(tid, 0.0))
            if v > best_val:
                best_val = v
                best_id = tid
        fired = False
        if best_id == ACT_LISTEN:
            speak_streak = 0
            onset_streak += 1
            if onset_streak >= speech_onset_confirm_ticks:
                speech_seen = True
            post_idle = 0
        elif best_id == ACT_IDLE:
            speak_streak = 0
            onset_streak = 0
            if speech_seen:
                post_idle += 1
                if post_idle >= fallback_ticks:
                    fired = True
        else:
            onset_streak = 0
            speak_streak += 1
            if speak_streak >= speak_confirm_ticks:
                fired = True
        if fired:
            amb_fires += 1
            speech_seen = False
            post_idle = 0
            onset_streak = 0
            speak_streak = 0

    cls = compute_classification_metrics(y_true, y_pred)
    mid_rate = mid_false / max(1, mid_total)
    spk_med = float(np.median(speak_lats)) if speak_lats else float("inf")
    amb_rate = amb_fires / max(1e-6, (len(ambient_tick_logits) * 0.24) / 60.0) if ambient_tick_logits else 0.0
    yld_rec = yield_rec / max(1, yield_total)
    yld_med = float(np.median(yield_lats)) if yield_lats else float("inf")
    ply_rate = play_pass / max(1, play_total)

    return {
        "classification": cls,
        "gate2_5": {
            "mid_speech_false_interrupt_rate": round(mid_rate, 4),
            "speak_latency_median_ms": round(spk_med, 2) if np.isfinite(spk_med) else None,
            "ambient_false_fire_per_min": round(amb_rate, 4),
            "yield_recall": round(yld_rec, 4),
            "yield_stop_latency_median_ms": round(yld_med, 2) if np.isfinite(yld_med) else None,
            "playing_listen_passthrough_rate": round(ply_rate, 4),
        },
    }


def grid_search_streaming_params(
    trajectories: Sequence[dict[str, Any]],
    ambient_tick_logits: Sequence[dict[int, float]],
) -> dict[str, Any]:
    """Select `(decision_bias, onset/speak/yield confirm ticks)` on `val` targeting all Gate 2.5 criteria."""
    best_score = -1e9
    best_cfg: dict[str, Any] = {}
    best_sim: dict[str, Any] = {}

    for b_idle in (-1.0, 0.0, 0.5, 1.0, 2.0):
        # 1. Search EVT_LISTENING parameters for this b_idle
        best_l_score = -1e9
        best_l_params = (0.0, 1, 1)
        l_trajs = [t for t in trajectories if int(t["evt_id"]) == EVT_LISTENING]
        for b_speak in (-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
            for onset_k in (1, 2, 3):
                for speak_k in (1, 2, 3):
                    bias = {ACT_SPEAK: b_speak, ACT_LISTEN: 0.0, ACT_IDLE: b_idle, ACT_YIELD: 0.0}
                    sim = simulate_streaming_fsm_on_trajectories(
                        l_trajs, ambient_tick_logits, bias,
                        speech_onset_confirm_ticks=onset_k, speak_confirm_ticks=speak_k, yield_confirm_ticks=1,
                    )
                    g = sim["gate2_5"]
                    mid = float(g["mid_speech_false_interrupt_rate"])
                    spk_lat = float(g["speak_latency_median_ms"] if g["speak_latency_median_ms"] is not None else 9999.0)
                    amb = float(g["ambient_false_fire_per_min"])
                    n_pass = int(mid <= 0.10) + int(spk_lat <= 480.0) + int(amb <= 0.2)
                    pen = max(0.0, mid - 0.10) * 4.0 + max(0.0, amb - 0.2) * 0.5 + max(0.0, spk_lat - 480.0) * 0.005
                    sc = n_pass * 10.0 + float(sim["classification"]["macro_f1"]) - pen - 1e-4 * (b_speak * b_speak + b_idle * b_idle)
                    if sc > best_l_score:
                        best_l_score = sc
                        best_l_params = (b_speak, onset_k, speak_k)

        # 2. Search EVT_PLAYING parameters for this b_idle
        best_p_score = -1e9
        best_p_params = (0.0, 1)
        p_trajs = [t for t in trajectories if int(t["evt_id"]) == EVT_PLAYING]
        for b_yield in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
            for yield_k in (1, 2, 3):
                bias = {ACT_SPEAK: 0.0, ACT_LISTEN: 0.0, ACT_IDLE: b_idle, ACT_YIELD: b_yield}
                sim = simulate_streaming_fsm_on_trajectories(
                    p_trajs, (), bias,
                    speech_onset_confirm_ticks=best_l_params[1], speak_confirm_ticks=1, yield_confirm_ticks=yield_k,
                )
                g = sim["gate2_5"]
                y_rec = float(g["yield_recall"])
                y_lat = float(g["yield_stop_latency_median_ms"] if g["yield_stop_latency_median_ms"] is not None else 9999.0)
                ply = float(g["playing_listen_passthrough_rate"])
                n_pass = int(y_rec >= 0.85) + int(y_lat <= 600.0) + int(ply >= 0.85)
                pen = max(0.0, 0.85 - y_rec) * 4.0 + max(0.0, 0.85 - ply) * 4.0 + max(0.0, y_lat - 600.0) * 0.005
                sc = n_pass * 10.0 + float(sim["classification"]["macro_f1"]) - pen - 1e-4 * (b_yield * b_yield)
                if sc > best_p_score:
                    best_p_score = sc
                    best_p_params = (b_yield, yield_k)

        b_speak, onset_k, speak_k = best_l_params
        b_yield, yield_k = best_p_params
        full_bias = {ACT_SPEAK: float(b_speak), ACT_LISTEN: 0.0, ACT_IDLE: float(b_idle), ACT_YIELD: float(b_yield)}
        full_sim = simulate_streaming_fsm_on_trajectories(
            trajectories, ambient_tick_logits, full_bias,
            speech_onset_confirm_ticks=onset_k, speak_confirm_ticks=speak_k, yield_confirm_ticks=yield_k,
        )
        g = full_sim["gate2_5"]
        spk_lat = float(g["speak_latency_median_ms"] if g["speak_latency_median_ms"] is not None else 9999.0)
        y_lat = float(g["yield_stop_latency_median_ms"] if g["yield_stop_latency_median_ms"] is not None else 9999.0)
        n_pass = (
            int(float(g["mid_speech_false_interrupt_rate"]) <= 0.10)
            + int(spk_lat <= 480.0)
            + int(float(g["ambient_false_fire_per_min"]) <= 0.2)
            + int(float(g["yield_recall"]) >= 0.85)
            + int(y_lat <= 600.0)
            + int(float(g["playing_listen_passthrough_rate"]) >= 0.85)
        )
        total_score = n_pass * 10.0 + float(full_sim["classification"]["macro_f1"]) + (best_l_score + best_p_score) * 0.05
        if total_score > best_score:
            best_score = total_score
            best_cfg = {
                "decision_bias": {str(k): v for k, v in full_bias.items()},
                "decision_bias_named": {CONTROL_NAMES[k]: v for k, v in full_bias.items()},
                "speech_onset_confirm_ticks": onset_k,
                "speak_confirm_ticks": speak_k,
                "yield_confirm_ticks": yield_k,
            }
            best_sim = full_sim

    return {
        **best_cfg,
        "objective_score": round(float(best_score), 6),
        "val_metrics": best_sim,
    }


def _run_gate2_option_c(args: argparse.Namespace, probe: OptionCProbe) -> dict[str, Any]:
    if args.bias_json:
        raise ValueError("--bias-json does not apply to Option C: calibration is frozen in the probe bundle")
    eval_records = [
        json.loads(line)
        for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_eval > 0:
        eval_records = eval_records[: args.max_eval]
    ambient_pcm = _load_pcm_16k_floored(args.ambient_wav, seed=9999) if args.ambient_wav else None
    utterances = [
        r
        for r in eval_records
        if r.get("audio_path") and r.get("evt_id") == EVT_LISTENING and r.get("action_id") == ACT_SPEAK
    ]
    with Gemma4AudioEngine(_option_c_engine_config(args)) as eng:
        eval_report = evaluate_streaming_replay(
            eng,
            eval_records,
            V09_ROOT,
            ambient_target_seconds=args.ambient_seconds,
            probe=probe,
            ambient_pcm=ambient_pcm,
        )
        multi_turn = check_multi_turn_audio_history(
            eng,
            [_load_pcm_16k_floored(V09_ROOT / r["audio_path"], seed=4000 + i) for i, r in enumerate(utterances[:3])],
            probe=probe,
        )
    if args.ambient_wav:
        eval_report["ambient_source"] = str(args.ambient_wav)
    support = eval_report["support"]
    ambient_s = eval_report["gate2_5"]["ambient_duration_s"]
    coverage = {
        "ambient_duration_s": ambient_s,
        **support,
        # A metric without a single clip reads as 0 false fires, so it must not count as a pass.
        "pass": bool(
            ambient_s >= OFFICIAL_AMBIENT_SECONDS - 0.24
            and support["mid_speech_clips"] > 0
            and support["yield_clips"] > 0
            and support["playing_listen_clips"] > 0
            and args.max_eval <= 0
        ),
    }
    return {
        "mode": "gate2",
        "model": str(args.model),
        "mmproj": str(args.mmproj),
        "probe_bundle": _probe_bundle_info(probe),
        "val_calibration": {"source": "probe bundle (frozen at export; eval is not used to calibrate)"},
        **eval_report,
        "multi_turn_audio_history": multi_turn,
        "coverage": coverage,
        "gate2_pass": bool(eval_report["gate2_pass"] and multi_turn["pass"] and coverage["pass"]),
    }


def run_gate2(args: argparse.Namespace) -> dict[str, Any]:
    probe = _load_probe(args)
    if probe is not None:
        return _run_gate2_option_c(args, probe)
    if args.ambient_wav:
        raise ValueError("--ambient-wav is only supported with --probe-dir")
    cfg = EngineConfig(
        model_path=str(args.model),
        mmproj_path=str(args.mmproj),
        n_ctx=8192,
        kv_q8_0=True,
        swa_full=True,
        require_patched_tokens=args.require_patched,
    )
    with Gemma4AudioEngine(cfg) as eng:
        onset_k = 1
        speak_k = 1
        yield_k = 1
        if args.bias_json:
            raw_cfg = json.loads(Path(args.bias_json).read_text(encoding="utf-8"))
            raw_bias = raw_cfg.get("decision_bias", raw_cfg)
            bias_int = {int(k): float(v) for k, v in raw_bias.items()}
            onset_k = int(raw_cfg.get("speech_onset_confirm_ticks", 1))
            speak_k = int(raw_cfg.get("speak_confirm_ticks", 1))
            yield_k = int(raw_cfg.get("yield_confirm_ticks", 1))
            val_report: dict[str, Any] = {
                "source": str(args.bias_json),
                "decision_bias": {str(k): v for k, v in bias_int.items()},
                "speech_onset_confirm_ticks": onset_k,
                "speak_confirm_ticks": speak_k,
                "yield_confirm_ticks": yield_k,
            }
        else:
            trajs, amb_logits = _collect_val_streaming_trajectories(
                eng, Path(args.val_jsonl), V09_ROOT, max_val=args.max_val
            )
            val_report = grid_search_streaming_params(trajs, amb_logits)
            bias_int = {int(k): float(v) for k, v in val_report["decision_bias"].items()}
            onset_k = int(val_report["speech_onset_confirm_ticks"])
            speak_k = int(val_report["speak_confirm_ticks"])
            yield_k = int(val_report["yield_confirm_ticks"])

        eval_records = [
            json.loads(line)
            for line in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.max_eval > 0:
            eval_records = eval_records[: args.max_eval]
        eval_report = evaluate_streaming_replay(
            eng,
            eval_records,
            V09_ROOT,
            decision_bias=bias_int,
            ambient_target_seconds=args.ambient_seconds,
            speech_onset_confirm_ticks=onset_k,
            speak_confirm_ticks=speak_k,
            yield_confirm_ticks=yield_k,
        )
        utterances = [
            r
            for r in eval_records
            if r.get("audio_path") and r.get("evt_id") == EVT_LISTENING and r.get("action_id") == ACT_SPEAK
        ]
        multi_turn = check_multi_turn_audio_history(
            eng,
            [_load_pcm_16k_floored(V09_ROOT / r["audio_path"], seed=4000 + i) for i, r in enumerate(utterances[:3])],
            cfg=SessionConfig(decision_bias=dict(bias_int), speak_confirm_ticks=speak_k),
        )
        return {
            "mode": "gate2",
            "model": str(args.model),
            "mmproj": str(args.mmproj),
            "val_calibration": val_report,
            **eval_report,
            "multi_turn_audio_history": multi_turn,
            "gate2_pass": bool(eval_report["gate2_pass"] and multi_turn["pass"]),
        }


# ---------------------------------------------------------------------------
# Gate 3 comparison
# ---------------------------------------------------------------------------


def build_gate3_comparison_md(
    q4_0: dict[str, Any],
    q4_km: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Build a Markdown comparison table for `Q4_0` vs `Q4_K_M` Gate 0/1/2 reports."""

    def _g(d: dict[str, Any], *keys: str, default: Any = "N/A") -> Any:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return default if cur is None else cur

    rows = [
        ("240ms probe median (ms)", _g(q4_0, "gate0", "probe_latency_240ms", "median_ms"), _g(q4_km, "gate0", "probe_latency_240ms", "median_ms")),
        ("Co-resident VRAM used (MiB)", _g(q4_0, "gate0", "vram_co_resident", "used_mib"), _g(q4_km, "gate0", "vram_co_resident", "used_mib")),
        ("Common Voice JA CER", _g(q4_0, "gate1", "common_voice_ja", "cer"), _g(q4_km, "gate1", "common_voice_ja", "cer")),
        ("CV JA CER delta (pt)", _g(q4_0, "gate1", "common_voice_ja", "cer_delta_pt"), _g(q4_km, "gate1", "common_voice_ja", "cer_delta_pt")),
        ("Tofulive leaks", _g(q4_0, "gate1", "tofulive", "total_leaks"), _g(q4_km, "gate1", "tofulive", "total_leaks")),
        ("Tofulive [skip] accuracy", _g(q4_0, "gate1", "tofulive", "skip_accuracy"), _g(q4_km, "gate1", "tofulive", "skip_accuracy")),
        ("Macro F1 (Gate 2)", _g(q4_0, "gate2", "classification", "macro_f1"), _g(q4_km, "gate2", "classification", "macro_f1")),
        ("F1: ACT_SPEAK", _g(q4_0, "gate2", "classification", "per_class", "ACT_SPEAK", "f1"), _g(q4_km, "gate2", "classification", "per_class", "ACT_SPEAK", "f1")),
        ("F1: ACT_LISTEN", _g(q4_0, "gate2", "classification", "per_class", "ACT_LISTEN", "f1"), _g(q4_km, "gate2", "classification", "per_class", "ACT_LISTEN", "f1")),
        ("F1: ACT_IDLE", _g(q4_0, "gate2", "classification", "per_class", "ACT_IDLE", "f1"), _g(q4_km, "gate2", "classification", "per_class", "ACT_IDLE", "f1")),
        ("F1: ACT_YIELD", _g(q4_0, "gate2", "classification", "per_class", "ACT_YIELD", "f1"), _g(q4_km, "gate2", "classification", "per_class", "ACT_YIELD", "f1")),
        ("Mid-speech false interrupt (<=0.10)", _g(q4_0, "gate2", "gate2_5", "mid_speech_false_interrupt_rate"), _g(q4_km, "gate2", "gate2_5", "mid_speech_false_interrupt_rate")),
        ("Speech-end -> SPEAK median ms (<=480)", _g(q4_0, "gate2", "gate2_5", "speak_latency_median_ms"), _g(q4_km, "gate2", "gate2_5", "speak_latency_median_ms")),
        ("5-min ambient false-fire /min (<=0.2)", _g(q4_0, "gate2", "gate2_5", "ambient_false_fire_per_min"), _g(q4_km, "gate2", "gate2_5", "ambient_false_fire_per_min")),
        ("YIELD recall (>=0.85)", _g(q4_0, "gate2", "gate2_5", "yield_recall"), _g(q4_km, "gate2", "gate2_5", "yield_recall")),
        ("YIELD stop median ms (<=600)", _g(q4_0, "gate2", "gate2_5", "yield_stop_latency_median_ms"), _g(q4_km, "gate2", "gate2_5", "yield_stop_latency_median_ms")),
        ("PLAYING-LISTEN pass-through (>=0.85)", _g(q4_0, "gate2", "gate2_5", "playing_listen_passthrough_rate"), _g(q4_km, "gate2", "gate2_5", "playing_listen_passthrough_rate")),
        ("Gate 2.5 PASS", _g(q4_0, "gate2", "gate2_pass"), _g(q4_km, "gate2", "gate2_pass")),
    ]

    lines = [
        "# Gate 3 Quantization Comparison (`Q4_0` vs `Q4_K_M`)",
        "",
        "| Metric | Q4_0 | Q4_K_M |",
        "| --- | ---: | ---: |",
    ]
    for label, v0, vkm in rows:
        lines.append(f"| {label} | {v0} | {vkm} |")
    md = "\n".join(lines) + "\n"
    summary = {"mode": "gate3-compare", "rows": [{"metric": r[0], "q4_0": r[1], "q4_km": r[2]} for r in rows]}
    return md, summary


def run_gate3_compare(args: argparse.Namespace) -> dict[str, Any]:
    def _load_opt(p: Path | None) -> dict[str, Any]:
        return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else {}

    q4_0 = {
        "gate0": _load_opt(args.q4_0_gate0),
        "gate1": _load_opt(args.q4_0_gate1),
        "gate2": _load_opt(args.q4_0_gate2),
    }
    q4_km = {
        "gate0": _load_opt(args.q4_km_gate0),
        "gate1": _load_opt(args.q4_km_gate1),
        "gate2": _load_opt(args.q4_km_gate2),
    }
    md, summary = build_gate3_comparison_md(q4_0, q4_km)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean-room Gate 0-3 evaluation suite for v09")
    p.add_argument("--mode", required=True, choices=("gate0", "gate1", "gate2", "gate3-compare"))
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    p.add_argument("--require-patched", dest="require_patched", action="store_true", default=True)
    p.add_argument("--no-require-patched", dest="require_patched", action="store_false")
    p.add_argument("--no-tts", action="store_true", help="Skip launching speech.exe during Gate 0")
    p.add_argument("--duplex-mode", action="store_true", help="Use EVT_LISTENING + ACT_SPEAK control path in Gate 1 CV eval")
    p.add_argument("--cv-eval-jsonl", type=Path, default=DEFAULT_CV_EVAL)
    p.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    p.add_argument("--eval-jsonl", type=Path, default=DEFAULT_EVAL_JSONL)
    p.add_argument("--baseline-json", type=Path, default=None)
    p.add_argument("--bias-json", type=Path, default=None)
    p.add_argument("--max-cv", type=int, default=0)
    p.add_argument("--max-tofulive", type=int, default=40)
    p.add_argument("--max-val", type=int, default=0)
    p.add_argument("--max-eval", type=int, default=0)
    p.add_argument("--ambient-seconds", type=float, default=300.0)
    p.add_argument("--probe-dir", type=Path, default=None, help="Evaluate Option C with this probe bundle.")
    p.add_argument("--ambient-wav", type=Path, default=None, help="Option C: recorded ambient audio for Gate 2.5.")
    p.add_argument("--max-listen", type=int, default=0, help="Option C Gate 1: cap on replayed listen clips.")
    p.add_argument("--q4-0-gate0", type=Path, default=None)
    p.add_argument("--q4-0-gate1", type=Path, default=None)
    p.add_argument("--q4-0-gate2", type=Path, default=None)
    p.add_argument("--q4-km-gate0", type=Path, default=None)
    p.add_argument("--q4-km-gate1", type=Path, default=None)
    p.add_argument("--q4-km-gate2", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "gate0":
        report = run_gate0(args)
        ok = bool(report["gate0_pass"])
    elif args.mode == "gate1":
        report = run_gate1(args)
        ok = bool(report["gate1_pass"])
    elif args.mode == "gate2":
        report = run_gate2(args)
        ok = bool(report["gate2_pass"])
    else:
        report = run_gate3_compare(args)
        ok = True

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.mode != "gate3-compare":
        compact = {k: v for k, v in report.items() if k not in ("samples",)}
        if "common_voice_ja" in compact and isinstance(compact["common_voice_ja"], dict):
            compact["common_voice_ja"] = {k: v for k, v in compact["common_voice_ja"].items() if k != "per_sample"}
        if "tofulive" in compact and isinstance(compact["tofulive"], dict):
            compact["tofulive"] = {k: v for k, v in compact["tofulive"].items() if k != "samples"}
        print(json.dumps(compact, ensure_ascii=False, indent=2))

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
